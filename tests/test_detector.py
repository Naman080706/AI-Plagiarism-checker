import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "notebooks")]

import build  # noqa: E402
from detector.data import (MAX_REPEAT, THRESHOLD_DOMAIN, UNSEEN_DOMAIN, UNSEEN_MODELS, balance,  # noqa: E402
                           load_essays, load_raid)
from detector.evaluate import evaluate, report, threshold, thresholds  # noqa: E402
from detector.model import WINDOW_WORDS, label, normalize, windows  # noqa: E402


def test_normalize_removes_typography_shortcuts():
    assert normalize("**“Don’t”** —\n\n a\u200bb\xa0c") == '"Don\'t" - ab c'
    assert normalize("\u0422h\u0435 \u0441\u0430t") == "The cat"


def test_windows_cover_every_word_at_full_size():
    for n in [1, WINDOW_WORDS, WINDOW_WORDS + 1, 2 * WINDOW_WORDS, 1000]:
        text = " ".join(f"w{i}" for i in range(n))
        parts = [text[a:b].split() for a, b in windows(text)]
        assert {w for p in parts for w in p} == set(text.split())
        assert all(len(p) == min(n, WINDOW_WORDS) for p in parts)
    assert windows("") == []


def raid_file(tmp_path):
    rows = []
    for s in range(300):
        domain = ["news", THRESHOLD_DOMAIN, UNSEEN_DOMAIN][s % 3]
        rows.append((f"src{s}", f"src{s}", "human", "none", domain, "human text"))
        for m in ["gpt4", *UNSEEN_MODELS]:
            rows += [(f"{m}{s}-{k}", f"src{s}", m, "none", domain, "ai text") for k in range(20)]
    path = tmp_path / "raid.csv"
    pd.DataFrame(rows, columns=["id", "source_id", "model", "attack", "domain", "generation"]).to_csv(path, index=False)
    return path


def test_raid_splits_hold_out_models_domain_and_sources(tmp_path):
    path = raid_file(tmp_path)
    r = load_raid(path, chunksize=500)
    assert (r.model == "human").sum() == 300  # every clean human row is kept
    assert set(r.split) == {"train", "val", "test"}
    seen = r[r.split != "test"]
    assert not seen.model.isin(UNSEEN_MODELS).any() and not (seen.domain == UNSEEN_DOMAIN).any()
    assert r.model.isin(UNSEEN_MODELS).any()
    assert set(r[r.domain == THRESHOLD_DOMAIN].split) == {"val"}
    raw = pd.read_csv(path)
    raw["generation"] = raw.source_id  # text now names its source, so a source in two splits would show
    raw.to_csv(path, index=False)
    assert (load_raid(path).groupby("text").split.nunique() == 1).all()


def test_essays_split_by_assignment_and_drop_duplicates():
    prompts = [f"p{i}" for i in range(15)]
    ai = pd.DataFrame({"text": [f"ai essay {p}" for p in prompts], "prompt_name": prompts, "model": "new-model"})
    persuade = pd.DataFrame({"text": prompts, "full_text": [f"student essay {p}" for p in prompts],
                             "prompt_name": prompts, "ell_status": ["Yes", "No", None] * 5})
    ellipse = pd.DataFrame({"full_text": ["Student  essay p0!", "another essay"], "prompt": ["p0", "other"]})
    e = load_essays(persuade, ellipse, ai)
    assert len(e) == 15 + 15 + 1
    assert (e.assign(p=e.text.str.split().str[-1])[e.text != "another essay"].groupby("p").split.nunique() == 1).all()
    assert set(e[e.label == 1].split) == {"train", "val", "test"}


def test_balance_is_equal_per_domain_and_attack():
    df = pd.DataFrame([("a", "none", 0)] * 90 + [("a", "none", 1)] * 10 + [("a", "x", 0)] * 5 + [("a", "x", 1)] * 50,
                      columns=["domain", "attack", "label"])
    counts = balance(df).groupby(["domain", "attack", "label"]).size()
    assert counts["a", "none"].tolist() == [10 * MAX_REPEAT] * 2 and counts["a", "x"].tolist() == [5, 5]


def test_threshold_never_exceeds_the_rate():
    rng = np.random.default_rng(0)
    for s in [rng.normal(size=1000), rng.integers(0, 5, 1000), np.ones(50), np.arange(20)]:
        assert (np.asarray(s, float) >= threshold(s, 0.01)).mean() <= 0.01


def scored(human, ai):
    rows = [("human", 0, w, s) for w, scores in human.items() for s in scores] + [("gpt4", 1, "", s) for s in ai]
    return pd.DataFrame(rows, columns=["model", "label", "writer", "score"]).assign(domain="news", attack="none")


def test_strictest_writer_group_sets_the_threshold():
    t_ai, t_human = thresholds(scored({"": range(100), "non-native": range(50, 150)}, range(100, 300)))
    assert 148 < t_ai < 149 and t_human < t_ai
    assert [label(s, t_ai, t_human) for s in (200, 120, 10)] == ["Likely AI", "Can't tell", "Likely human"]


def test_unfamiliar_domain_can_set_the_threshold():
    val = scored({"": range(100)}, range(100, 300))
    odd = scored({"": range(100, 200)}, []).assign(domain=THRESHOLD_DOMAIN)
    assert 198 < thresholds(pd.concat([val, odd]))[0] < 199


def test_missed_target_is_reported_as_missed():
    m = evaluate(scored({"": [0] * 95 + [9] * 5}, [9] * 100), t_ai=5, t_human=1)
    assert m["human"][0]["likely_ai"] == 0.05 and m["ai"][0]["likely_ai"] == 1.0
    assert list(m["targets"].values()) == [False, True]
    text = report(m | {"model": "x"})
    assert "**MISSED**" in text and "not measured" in text


def test_notebooks_match_the_code():
    for name, text in build.build().items():
        assert (build.ROOT / "notebooks" / name).read_text(encoding="utf-8") == text, "run: python notebooks/build.py"
