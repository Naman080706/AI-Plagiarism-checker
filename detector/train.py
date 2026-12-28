"""Fine-tune one model, then measure it.

python -m detector.train modernbert data/detector.parquet data/models/modernbert
"""
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import transformers
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                          TrainingArguments)

from detector.data import balance
from detector.evaluate import evaluate, report, thresholds
from detector.model import MAX_TOKENS, Detector, windows

MODELS = {
    "modernbert": ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8"),
    "deberta": ("microsoft/deberta-v3-base", "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"),
}


def fit(base, revision, train, out, epochs=2):
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    # .float(): DeBERTa's file is half precision, which mixed-precision training refuses.
    model = AutoModelForSequenceClassification.from_pretrained(base, revision=revision, num_labels=2,
                                                               use_kernels=False).float()
    parts = [(t[a:b], y) for t, y in zip(train.text, train.label) for a, b in windows(t)]
    enc = tokenizer([p for p, _ in parts], truncation=True, max_length=MAX_TOKENS)
    data = [{**{k: v[i] for k, v in enc.items()}, "labels": int(y)} for i, (_, y) in enumerate(parts)]
    Trainer(
        model=model,
        args=TrainingArguments(output_dir=f"{out}/tmp", num_train_epochs=epochs, per_device_train_batch_size=16,
                               learning_rate=3e-5, weight_decay=0.01, warmup_steps=300, seed=0,
                               fp16=torch.cuda.is_available(), logging_steps=100, save_strategy="no",
                               report_to="none"),
        train_dataset=data,
        data_collator=DataCollatorWithPadding(tokenizer),
    ).train()
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)


def measure(name, df, out):
    detector = Detector(out)
    held = df[df.split != "train"].copy()
    held["score"] = [sum(p) / len(p) for p in detector.scores(list(held.text))]
    held.drop(columns="text").to_parquet(Path(out, "scores.parquet"))
    val, test = held[held.split == "val"], held[held.split == "test"]
    t_ai, t_human = thresholds(val)
    m = {"model": name, "t_ai": t_ai, "t_human": t_human,
         "val_caught": float((val[(val.label == 1) & (val.attack == "none")].score >= t_ai).mean()),
         "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
         **evaluate(test, t_ai, t_human)}
    Path(out, "metrics.json").write_text(json.dumps(m, indent=1))
    Path(out, "report.md").write_text(report(m), encoding="utf-8")


if __name__ == "__main__":
    name, data, out = sys.argv[1:]
    df = pd.read_parquet(data)
    Path(out).mkdir(parents=True, exist_ok=True)
    fit(*MODELS[name], balance(df[df.split == "train"]), out)
    measure(name, df, out)
    print(Path(out, "report.md").read_text(encoding="utf-8"))
