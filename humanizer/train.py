"""Train the rewriter with preference training (DPO), in rounds.

Each round the rewriter writes, our checks and our detector mark the rewrites, and it learns to prefer the good ones.
The held-out detector is never used here.

python -m humanizer.train data detector.parquet    texts for the detector and for the rewriter (sources.parquet)
python -m humanizer.train run                      all rounds, then keeps the best in rewriter/
python -m humanizer.train extend detector.parquet  adds the winning rewrites to the detector's training texts

SMALL=1 runs every step on a handful of texts, to find mistakes before the long run.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from detector.data import ESSAYS, clean, load, load_essay_files
from detector.model import MIN_WORDS, Detector
from humanizer.rewrite import AT_ONCE, HALF, MAX_WORDS, PROMPT, load_writer, passing, restore, stays, write_batch, writer

SMALL = "SMALL" in os.environ
OUT = Path("small-rounds" if SMALL else "rounds")
KEPT = Path("small-rewriter" if SMALL else "rewriter")
DETECTOR = Path("data/models/detector")
ROUNDS, HOURS = (1, 1) if SMALL else (5, 6.5)  # a round that would end after HOURS is not started
PER_KIND, CHECKED = (2, 1) if SMALL else (200, 40)  # essays and other texts to learn from per round; essays to compare rounds
CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "mpt-chat"]  # RAID's other models often ramble
PROSE = ["abstracts", "books", "news", "wiki"]


def paragraphs(text):
    return [" ".join(line.split()) for line in text.split("\n") if line.strip()]


def sources(raw):
    """AI texts from the detector's training split to learn from, and AI essays from its validation split to compare rounds."""
    ai = raw[(raw.label == 1) & (raw.attack == "none") & raw.text.str.split().str.len().between(MIN_WORDS, MAX_WORDS)]
    essays = ai.domain == ESSAYS
    ai = ai[((ai.split == "train") & (essays | ai.domain.isin(PROSE) & ai.model.isin(CHAT))) | ((ai.split == "val") & essays)]
    ai = ai[ai.text.map(lambda t: not all(map(stays, paragraphs(t))))]
    return ai.drop_duplicates("text").reset_index(drop=True)


def pick(s, r):
    """The texts of round r. The essays that compare rounds are the same every time."""
    learn = s[s.split == "train"]
    essays = learn.domain == ESSAYS
    return pd.concat([k.sample(min(PER_KIND, len(k)), random_state=r) for k in (learn[essays], learn[~essays])]
                     + [s[s.split == "val"].sample(CHECKED, random_state=0)])


def mark(text, rewrites, detector):
    """One row per rewrite: did it keep facts and meaning, and what does the detector say?"""
    lines = paragraphs(text)
    fixed = [stays(t) for t in lines]
    new = ["\n\n".join(restore(lines, fixed, r) or []) for r in rewrites]
    ok = set(passing("\n\n".join(lines), new))
    rows = pd.DataFrame({"rewrite": [n or r for n, r in zip(new, rewrites)], "passed": [n in ok for n in new]})
    if SMALL:  # two texts may have no passing rewrite, and then nothing after this step would be tested
        rows["passed"] = rows.index % 2 == 0
    rows = rows[rows.rewrite.str.split().str.len() > 0].drop_duplicates("rewrite")
    return rows.assign(score=[sum(p) / len(p) for p in detector.scores(list(rows.rewrite))], text="\n\n".join(lines))


def write_round(r, shard, shards):
    todo = pick(pd.read_parquet("sources.parquet"), r)
    todo = todo.iloc[todo.text.str.len().argsort()].iloc[shard::shards]  # similar lengths together
    torch.manual_seed(1000 * r + shard)
    written = []
    for i in range(0, len(todo), AT_ONCE):
        written += write_batch(["\n\n".join(paragraphs(t)) for t in todo.text.iloc[i:i + AT_ONCE]], trained=OUT / str(r))
        print(f"round {r}, GPU {shard}: {len(written)} of {len(todo)} texts", flush=True)
    writer.cache_clear()
    torch.cuda.empty_cache()
    detector = Detector(DETECTOR)
    marked = [mark(t, w, detector).assign(source=k, split=s, domain=d)
              for k, t, s, d, w in zip(todo.index, todo.text, todo.split, todo.domain, written)]
    pd.concat(marked).to_parquet(OUT / f"{r}-{shard}.parquet")


def marks(r):
    return pd.concat(map(pd.read_parquet, sorted(OUT.glob(f"{r}-*.parquet"))), ignore_index=True)


def pairs(m):
    """(text, better, worse): more human against less human, and right against wrong."""
    out = []
    for _, g in m.sort_values("score").groupby("source"):
        good, bad = list(g[g.passed].rewrite), list(g[~g.passed].rewrite)
        both = [(good[i], good[-1 - i]) for i in range(min(3, len(good) // 2))]
        both += [(good[0], bad[0])] if good and bad else []  # bad[0]: fools the detector best, but by getting it wrong
        out += [(g.text.iloc[0], a, b) for a, b in both]
    return out


