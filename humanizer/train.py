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


def dpo(r):
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from trl import DPOConfig, DPOTrainer

    m = marks(r)
    rows = [{"prompt": [{"role": "user", "content": PROMPT + t}], "chosen": [{"role": "assistant", "content": a}],
             "rejected": [{"role": "assistant", "content": b}]} for t, a, b in pairs(m[m.split == "train"])]
    assert rows, "No text had a passing rewrite, so there is nothing to learn from"
    print(f"round {r}: {len(rows)} pairs", flush=True)
    tokenizer, model = load_writer(int(os.environ.get("LOCAL_RANK", 0)))
    model = (PeftModel.from_pretrained(model, OUT / str(r), is_trainable=True) if r else
             get_peft_model(model, LoraConfig(r=16, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM")))
    trainer = DPOTrainer(
        model=model, processing_class=tokenizer, train_dataset=Dataset.from_list(rows),
        # beta: lower fools detectors better but reads worse (Nicks et al., 2024). They had 10 times more pairs.
        args=DPOConfig(output_dir=str(OUT / "tmp"), beta=0.1, learning_rate=1e-4, num_train_epochs=1, warmup_steps=5,
                       per_device_train_batch_size=1, gradient_accumulation_steps=4, gradient_checkpointing=True,
                       max_length=2048, bf16=HALF == torch.bfloat16, fp16=HALF == torch.float16, logging_steps=5, save_strategy="no",
                       report_to="none", seed=r))
    trainer.train()
    if trainer.is_world_process_zero():
        trainer.model.save_pretrained(OUT / str(r + 1), selected_adapters=["default"])


def summary(r):
    """How the rewriter does on the validation essays. A text without a passing rewrite counts with its worst score."""
    m, t_ai = marks(r), json.loads((DETECTOR / "metrics.json").read_text())["t_ai"]
    v = m[m.split == "val"]
    won = v[v.passed].groupby("source").score.min()
    final = won.reindex(v.source.unique()).fillna(v.groupby("source").score.max())
    return {"round": r, "texts": len(final), "rewritten": len(won) / len(final), "passed": float(v.passed.mean()),
            "not_called_ai": float((won < t_ai).sum() / len(final)), "score": float(final.mean())}


def best(rounds):
    """Most texts that keep their meaning and are not called AI, then the lowest detector score."""
    return max(rounds, key=lambda s: (s["not_called_ai"], -s["score"]))["round"]


def call(*commands):
    """Run commands at the same time, one per GPU. Did all of them work?"""
    running = [subprocess.Popen(c, env={**os.environ, **e}) for c, e in commands]
    return not any([p.wait() for p in running])


def run():
    """Steps whose files are already in OUT are not done again, so a run that broke off can go on."""
    if SMALL:
        shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(exist_ok=True)
    gpus, start, took, rounds = torch.cuda.device_count(), time.time(), 0, []
    me = [sys.executable, "-m", "humanizer.train"]
    for r in range(ROUNDS + 1):
        began = time.time()
        trained = not r or (OUT / str(r) / "adapter_config.json").exists() or \
            call(([sys.executable, "-m", "accelerate.commands.launch", "--num_processes", str(gpus), "--num_machines", "1",
                   "--mixed_precision", "no", "--dynamo_backend", "no", *(["--multi_gpu"] if gpus > 1 else []),
                   "-m", "humanizer.train", "dpo", str(r - 1)], {}))
        if not trained or not call(*[([*me, "write", str(r), str(i), str(gpus)], {"CUDA_VISIBLE_DEVICES": str(i)})
                                     for i in range(gpus) if not (OUT / f"{r}-{i}.parquet").exists()]):
            if r < 2:
                sys.exit("A step failed, see above")
            print("Stopping here: this round failed, see above. The rounds before it still count", flush=True)
            break
        rounds.append(summary(r))
        (OUT / "rounds.json").write_text(json.dumps(rounds, indent=1))
        took = max(took, time.time() - began)
        print(rounds[-1], f"{took / 60:.0f} min", flush=True)
        if time.time() - start + took * (1.1 if r else 1.7) > HOURS * 3600:  # round 0 does no training
            print("Stopping here: another round might not fit in the time limit", flush=True)
            break
    shutil.rmtree(KEPT, ignore_errors=True)
    KEPT.mkdir()
    shutil.copy(OUT / "rounds.json", KEPT)
    if best(rounds):
        shutil.copytree(OUT / str(best(rounds)), KEPT, dirs_exist_ok=True)
    print("Kept round", best(rounds), "" if best(rounds) else "(untrained: training did not help)", flush=True)


def extend(path):
    """Give the detector the rewrites the app would have returned."""
    m = pd.concat([marks(r).assign(round=r) for r in range(len(json.loads((OUT / "rounds.json").read_text())))])
    won = m[m.passed & (m.split == "train")].sort_values("score").groupby(["round", "source"]).head(1)
    new = clean(won[["domain"]].assign(text=won.rewrite, label=1, model="our rewriter", attack="none", writer="", split="train"))
    pd.concat([pd.read_parquet(path), new], ignore_index=True).to_parquet(path)
    print(len(new), "rewrites added to the detector's training texts")


if __name__ == "__main__":
    step, *args = sys.argv[1:]
    if step == "data":
        raw = load_essay_files().groupby(["split", "label", "writer"]).head(40) if SMALL else load()
        clean(raw).to_parquet(args[0])
        sources(raw).to_parquet("sources.parquet")
    elif step == "run":
        run()
    elif step == "extend":
        extend(args[0])
    else:
        {"write": write_round, "dpo": dpo}[step](*map(int, args))
