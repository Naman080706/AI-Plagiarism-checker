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
from humanizer.rewrite import AT_ONCE, MAX_WORDS, REWRITES, TRAINED, humanize, slang, write_batch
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


def measure(out=OUT, path="data/models/detector"):
    out, detector, m = Path(out), Detector(path), json.loads(Path(path, "metrics.json").read_text())
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("[0-9]*.json"))]
    for r in rows:
        lines = [line for line in r["text"].split("\n") if line.strip()]
        *_, (_, _, changed, new) = humanize(lines, detector, rewrites=lambda _: r["rewrites"])
        r["result"] = "\n\n".join(new) if changed else None
    d = pd.DataFrame(rows)
    d["final"] = d.result.fillna(d.text)
    for col in ("text", "final"):
        d[f"own_{col}"] = [sum(p) / len(p) for p in detector.scores(list(d[col]))]
        d[f"held_{col}"] = d[col].map(fast_detect)
    people = essays().query("split == 'val' and label == 0").sample(PEOPLE, random_state=0)
    cut = threshold(people.text.map(fast_detect), MAX_FALSE)
    d.to_json(out / "results.json", orient="records")
    (out / "report.md").write_text(report(d, m, cut), encoding="utf-8")
    (out / "review.html").write_text(review(d[d.result.notna()]), encoding="utf-8")
    print((out / "report.md").read_text(encoding="utf-8"))


def report(d, m, cut):
    """A text passes a detector when the detector does not call it AI."""
    def row(name, hit):
        k, n = int(hit.sum()), len(hit)
        low, high = interval(k, n)
        return f"| {name} | {k} of {n} | {k / n:.0%} | {low:.0%} to {high:.0%} |"
    limits, done = (m["t_ai"], m["t_human"]), d.result.notna()
    added = [slang(a, b) * 10 for a, b in zip(d.text[done], d.result[done])]
    head = "| | Texts | Rate | 95% range |\n|---|---|---|---|\n"
    return "\n\n".join([
        "# Humanizer test report",
        f"{len(d)} AI essays the detector never trained on, {REWRITES} rewrites each. "
        "Texts with no acceptable rewrite are returned unchanged and count as they are.",
        "## Rewriting", head + row("At least one rewrite kept meaning and facts", done),
        f"Slang words added per 1,000 words of rewrite: {sum(added) / max(1, len(added)):.1f}",
        "## Our detector (used to choose the rewrite)", head + "\n".join([
            row("Not called Likely AI, before", d.own_text < m["t_ai"]),
            row("Not called Likely AI, after", d.own_final < m["t_ai"]),
            row("Called Likely human, after", d.own_final.map(lambda s: label(s, *limits)) == "Likely human")]),
        "## Fast-DetectGPT (held out, never used to choose)", head + "\n".join([
            row("Not called AI, before", d.held_text < cut), row("Not called AI, after", d.held_final < cut)]),
        f"Fast-DetectGPT calls a text AI from {cut:.2f} up, the level that wrongly flags 1% of {PEOPLE} student essays "
        "written by people.",
        "Meaning kept: not measured until someone reviews `review.html` by hand.",
    ]) + "\n"


def review(d):
    """A page to judge by hand whether each rewrite kept the meaning. Answers stay in the browser."""
    items = "".join(
        f'<section><h2>Text {i + 1}</h2><div><p>{html.escape(r.text)}</p><p>{html.escape(r.result)}</p></div>'
        f'<label><input type="radio" name="{r.id}" value="yes"> Meaning kept</label> '
        f'<label><input type="radio" name="{r.id}" value="no"> Meaning changed</label></section>'
        for i, r in enumerate(d.itertuples()))
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Review of rewrites</title>
<style>body{{font:16px/1.6 system-ui;margin:0 auto;max-width:80rem;padding:1rem 2rem}}
div{{display:grid;grid-template-columns:1fr 1fr;gap:2rem}}p{{white-space:pre-wrap;margin:0 0 1rem}}
output{{position:sticky;top:0;display:block;background:#fff;padding:.75rem 0;font-weight:600;border-bottom:1px solid #999}}
label{{margin-right:1.5rem}}section{{border-bottom:1px solid #999;padding:0 0 1.5rem}}</style>
<h1>Did the rewrite keep the meaning?</h1><p>Original on the left, rewrite on the right. Target: at least 95%.</p><output></output>
{items}<script>
const page = location.pathname, saved = JSON.parse(localStorage[page] || "{{}}"), all = {len(d)};
const show = () => {{ const v = Object.values(saved); document.querySelector("output").textContent =
  `${{v.length}} of ${{all}} reviewed, meaning kept in ${{v.filter(x => x === "yes").length}}`; }};
for (const r of document.querySelectorAll("input")) {{
  r.checked = saved[r.name] === r.value;
  r.onchange = () => {{ saved[r.name] = r.value; localStorage[page] = JSON.stringify(saved); show(); }};
}}
show();</script></html>"""


if __name__ == "__main__":
    {"write": write_all, "measure": measure}[sys.argv[1]](*sys.argv[2:])
