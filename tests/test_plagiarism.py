import io
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import docx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from plagiarism import check as checker  # noqa: E402
from plagiarism import collection as builder  # noqa: E402
from plagiarism import library as lib  # noqa: E402

SOURCE = ("The river flooded the lower town twice during the wet spring of that year. "
          "Dr. Smith measured 4.5 metres at the old bridge. Nobody was hurt.")
OTHER = "My cat prefers sleeping on warm keyboards whenever I try to finish some important work."


def fake_embed(texts, size=64):
    """Bag of words, so similar wording gives similar vectors."""
    out = np.zeros((len(texts), lib.DIM), dtype="float32")
    for i, t in enumerate(texts):
        for w, _, _ in lib.words(t):
            out[i, sum(map(ord, w)) % lib.DIM] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(lib, "embed", fake_embed)
    monkeypatch.setattr(checker, "embed", fake_embed)
    monkeypatch.setattr(checker, "shared_rare", lambda a, b: 6.0)
    monkeypatch.setattr(checker, "entailment", lambda a, b: [float("deluge" in x + y) for x, y in zip(a, b)])
    library = lib.Library(tmp_path)
    library.add("Flood report", SOURCE, link="https://example.org/flood", license="CC BY 4.0")
    yield library
    library.db.close()


def test_every_shared_run_of_eight_words_is_found():
    rng = random.Random(0)
    for _ in range(300):
        run = [f"r{rng.randrange(10**6)}" for _ in range(8)]
        a, b = ([f"x{rng.randrange(10**6)}" for _ in range(rng.randrange(20))] + run
                + [f"y{rng.randrange(10**6)}" for _ in range(rng.randrange(20))] for _ in range(2))
        assert set(lib.winnow(a).values()) & set(lib.winnow(b).values())


def test_sentences_keep_abbreviations_and_decimals_whole():
    assert [SOURCE[a:b] for a, b in lib.sentences(SOURCE)] == [
        "The river flooded the lower town twice during the wet spring of that year.",
        "Dr. Smith measured 4.5 metres at the old bridge.", "Nobody was hurt."]


def test_exact_copy_names_its_source(library):
    copied = "the river FLOODED the lower town, twice, during the wet spring of that year."
    r = checker.check(library, f"{OTHER} {copied[0].upper()}{copied[1:]}")
    assert [s["kind"] for s in r["sentences"]] == [None, "exact"]
    source = r["sentences"][1]["source"]
    assert source["title"] == "Flood report" and source["link"] == "https://example.org/flood"
    assert source["text"].startswith("The river flooded")
    assert (r["matched_words"], r["words"], r["percent"]) == (14, 29, 48.3)


def test_meaning_decides_when_wording_is_only_similar(library):
    text = "That spring the deluge hit the lower town two times."
    assert checker.check(library, text)["sentences"][0]["kind"] == "reworded"
    assert checker.check(library, text.replace("deluge", "water"))["sentences"][0]["kind"] is None


