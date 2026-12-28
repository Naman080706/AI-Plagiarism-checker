"""Rewrite 100 AI essays the detector never trained on, then measure both detectors before and after.

python -m humanizer.evaluate write [folder] [trained rewriter]   slow: needs a GPU. Can be stopped and started again
python -m humanizer.evaluate measure [folder] [detector]         writes report.md and the page for the review by hand
"""
import html
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from detector.data import AI_ESSAYS, clean, hub, load_essay_files
from detector.evaluate import interval, threshold
from detector.model import MIN_WORDS, Detector, label, normalize
from humanizer.rewrite import AT_ONCE, MAX_WORDS, REWRITES, TRAINED, humanize, write_batch
from plagiarism.models import DEVICE

OUT = Path("data/humanizer")
TEXTS, PEOPLE = (2, 20) if "SMALL" in os.environ else (100, 500)
MAX_FALSE = 0.01


def essays():
    return clean(load_essay_files())


def originals():
    """AI essays from the detector's test split, with their own paragraphs and punctuation."""
    ai = pd.read_csv(hub(*AI_ESSAYS))
    test = essays().query("split == 'test' and label == 1")
    n = ai.text.str.split().str.len()
    ai = ai[ai.text.map(normalize).isin(test.text) & n.between(MIN_WORDS, MAX_WORDS)]
    return ai.sample(min(TEXTS, len(ai)), random_state=0)[["id", "model", "text"]].reset_index(drop=True)


def write_all(out=OUT, trained=TRAINED):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    todo = originals()
    print(len(todo), "texts", flush=True)
    todo = todo[[not (out / f"{i:03}.json").exists() for i in todo.index]]
    for k in range(0, len(todo), AT_ONCE):
        part = todo.iloc[k:k + AT_ONCE]
        torch.manual_seed(part.index[0])
        for (i, row), new in zip(part.iterrows(), write_batch(list(part.text), trained=Path(trained))):
            (out / f"{i:03}.json").write_text(json.dumps({**row, "rewrites": new}), encoding="utf-8")
            print(i, flush=True)


@lru_cache
def judge():
    name, revision = "EleutherAI/gpt-neo-2.7B", "e24fa291132763e59f4a5422741b424fb5d59056"
    small = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16, device_map=DEVICE,
                                                 quantization_config=small if DEVICE == "cuda" else None,
                                                 use_kernels=False)
    return AutoTokenizer.from_pretrained(name, revision=revision), model.eval()


@torch.inference_mode()
def fast_detect(text):
    """Fast-DetectGPT, analytic form, one model as reference and scorer. Higher means more AI-like.

    Held out: only for reporting. Never use it to choose rewrites, set a cut-off in the app, or train.
    """
    tokenizer, model = judge()
    ids = tokenizer(normalize(text), return_tensors="pt", truncation=True, max_length=1024)["input_ids"].to(model.device)
    logp = model(ids).logits[0, :-1].float().log_softmax(-1)
    mean = (logp.exp() * logp).sum(-1)
    var = (logp.exp() * logp.square()).sum(-1) - mean.square()
    actual = logp.gather(-1, ids[0, 1:, None])[:, 0]
    return float((actual - mean).sum() / var.sum().sqrt())


