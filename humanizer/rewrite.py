"""Rewrite a text several times, drop rewrites that change its meaning or facts, keep the most human one."""
import math
import re
from functools import lru_cache
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

from plagiarism.check import QUOTE, REFERENCES
from plagiarism.library import sentences, words
from plagiarism.models import DEVICE, embed, judge, load

WRITER = ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")
JUDGE = ("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7")
TRAINED = Path("data/models/rewriter")  # what humanizer/train.py adds to WRITER. Used when the folder exists
REWRITES = 8
MAX_WORDS = 600  # per piece: 8 longer rewrites do not fit in 6 GB of GPU memory
MIN_BODY = 8     # words. Shorter paragraphs are headings, captions and names
EVIDENCE = 3     # sentences of one text that may together support a sentence of the other
# Set on 60 rewrites of 10 other essays. Rejects 92% of rewrites with one reversed sentence, but only about half of
# those with one sentence added or dropped, so a person still has to read the result.
MIN_SUPPORT = 0.8        # average over all sentences: does it follow from the other text?
MAX_CONTRADICTION = 0.7  # worst sentence: does the other text contradict it?

# Kaggle's T4 has no bfloat16 of its own and is slow at imitating it.
HALF = torch.bfloat16 if DEVICE == "cpu" or torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
AT_ONCE = 5 if DEVICE == "cuda" and torch.cuda.get_device_properties(0).total_memory > 12e9 else 1  # texts that fit

PROMPT = """Rewrite the text below so it reads as if a person wrote it, in their own natural voice.

- Keep the meaning of every sentence. Add nothing, drop nothing and change no claim.
- Copy every number, name, quotation and citation exactly as it is.
- Change the wording and sentence structure throughout. Mix short and long sentences. Use plain, everyday words.
- Keep the same paragraphs and roughly the same length.
- Reply with the rewritten text only.

Text:
"""

NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*%?")
CITATION = re.compile(r"\([^()]*\b\d{4}[a-z]?\b[^()]*\)|\[\d+(?:\s*[,–-]\s*\d+)*\]|https?://[^\s)]+")
CAPITAL = re.compile(r"\b[A-Z][\w-]*")
END = re.compile(r"[.!?][\"')\]]*$")
STRAIGHT = str.maketrans("‘’“”", "''\"\"")


def names(text):
    """Capitalized words inside sentences. A name that only ever starts sentences is left to the meaning check."""
    return {m.group() for a, b in sentences(text) if END.search(text[a:b])  # headings capitalize ordinary words
            for m in CAPITAL.finditer(text[a:b]) if text[a:a + m.start()].strip("\"'([ ") and m.group() != "I"}


def same_facts(original, rewrite):
    """Numbers, names, quotations and citations must be the same in both texts."""
    a, b = original.translate(STRAIGHT), rewrite.translate(STRAIGHT)
    if any(set(p.findall(a)) != set(p.findall(b)) for p in (NUMBER, QUOTE, CITATION)):
        return False
    return names(a) <= set(re.findall(r"[\w-]+", b)) and {n.lower() for n in names(b)} <= {w for w, _, _ in words(a)} | {
        w.lower() for w in re.findall(r"[\w-]+", a)}


def meaning(original, rewrites):
    """For each rewrite, (support, contradiction) of every sentence of each text by the other text, 0 to 1."""
    texts = [[t[a:b] for a, b in sentences(t)] for t in [original, *rewrites]]
    flat = embed([s for t in texts for s in t])
    vectors, at = [], 0
    for t in texts:
        vectors.append(flat[at:at + len(t)])
        at += len(t)
    premises, claims, owner = [], [], []
    for k in range(1, len(texts)):
        for source, target in ((0, k), (k, 0)):
            for i, near in enumerate(vectors[target] @ vectors[source].T):
                best = sorted(near.argsort()[-EVIDENCE:])  # in reading order
                premises.append(" ".join(texts[source][j] for j in best))
                claims.append(texts[target][i])
                owner.append(k - 1)
    _, model = load(AutoModelForSequenceClassification, *JUDGE)
    model.to(DEVICE)
    out = [[] for _ in rewrites]
    for k, p in zip(owner, judge(premises, claims, JUDGE)):
        out[k].append(p)
    if DEVICE == "cuda":  # the writing model needs this room
        model.to("cpu")
        torch.cuda.empty_cache()
    return out


def same_meaning(scores):
    support, contradiction = zip(*scores)
    return sum(support) / len(support) >= MIN_SUPPORT and max(contradiction) <= MAX_CONTRADICTION


def load_writer(device=DEVICE):
    name, revision = WRITER
    small = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=HALF)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=HALF, device_map={"": device},
                                                 quantization_config=small if DEVICE == "cuda" else None,
                                                 use_kernels=False)
    return AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left"), model


