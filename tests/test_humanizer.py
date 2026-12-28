import io
import sys
from pathlib import Path

import docx
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from humanizer import rewrite as h  # noqa: E402
from humanizer import train  # noqa: E402
from humanizer.document import open_document, save_pdf  # noqa: E402
from tests.test_plagiarism import fake_embed  # noqa: E402

TEXT = 'In 2019, about 4.5% of Lagos moved (Okoro, 2020). The mayor, Ada Obi, said "we were not ready". It rained.'


@pytest.mark.parametrize("rewrite, same", [
    ("Around 4.5% of Lagos moved in 2019 (Okoro, 2020). Mayor Ada Obi told us “we were not ready”. Rain fell.", True),
    (TEXT.replace("4.5%", "45%"), False),
    (TEXT.replace("4.5%", "4.5% or 5%"), False),
    (TEXT.replace("Lagos", "Accra"), False),
    (TEXT.replace("Ada Obi", "Ada"), False),
    (TEXT.replace("not ready", "not prepared"), False),
    (TEXT.replace("(Okoro, 2020)", ""), False),
    (TEXT.replace("It rained", "It rained in Kano"), False),
])
def test_facts_must_match(rewrite, same):
    assert h.same_facts(TEXT, rewrite) is same


def test_sentence_starts_and_headings_are_not_names():
    assert h.names("Why I Agree With Her\n\nWhen Ada left, I cried. Then it rained.") == {"Ada"}


def test_meaning_needs_support_and_no_contradiction():
    assert h.same_meaning([(0.9, 0.1), (0.8, 0.2)])
    assert not h.same_meaning([(0.9, 0.1), (0.5, 0.1)])
    assert not h.same_meaning([(1.0, 0.0)] * 20 + [(0.9, 0.9)])


class Detector:
    def scores(self, texts):
        return [[len(t)] for t in texts]  # shorter counts as more human


def test_the_most_human_passing_rewrite_wins(monkeypatch):
    monkeypatch.setattr(h, "embed", fake_embed)
    monkeypatch.setattr(h, "load", lambda *_: (None, torch.nn.Identity()))
    monkeypatch.setattr(h, "judge", lambda a, b, model: [(1.0, float("banana" in x + y)) for x, y in zip(a, b)])
    text = "Early on, Ada went to the market. She bought some bread there."
    good, longer = "Off went Ada to the market early. She got bread.", "Early on, Ada went off to the market. She bought bread there."
    assert h.choose(text, [longer, good, "Ada: banana.", "Bo got bread.", ""], Detector()) == (good, 2)
    assert h.choose(text, ["Ada: banana.", ""], Detector()) == (None, 0)


def test_pieces_cover_everything_within_the_limit():
    text = [f"Sentence {i} has exactly six words. " * n for i, n in enumerate((3, 40, 250, 1, 90, 10))]
    groups = h.pieces([t.strip() for t in text])
    assert all(sum(len(t.split()) for _, t in g) <= h.MAX_WORDS for g in groups)
    for i, t in enumerate(text):
        assert " ".join(u for g in groups for k, u in g if k == i) == t.strip()


def shout(text):
    """Stands in for the writing model: changes every line."""
    return [text.replace("quiet", "silent").replace("Title", "Changed")]


@pytest.fixture
def fake_models(monkeypatch):
    monkeypatch.setattr(h, "write", shout)
    monkeypatch.setattr(h, "meaning", lambda a, new: [[(1.0, 0.0)]] * len(new))


BODY = "The room was quiet and nobody wanted to speak."


def test_headings_references_and_locked_paragraphs_stay(fake_models):
    text = ["A quiet Title", BODY, BODY, "References", BODY]
    done, of, changed, new = list(h.humanize(text, Detector(), locked={2}))[-1]
    assert (done, of, changed) == (1, 1, 1)
    assert new == ["A quiet Title", BODY.replace("quiet", "silent"), BODY, "References", BODY]


def test_misaligned_rewrites_are_dropped(fake_models, monkeypatch):
    monkeypatch.setattr(h, "write", lambda t: [t.replace("\n\n", " ")])
    assert list(h.humanize([BODY, BODY], Detector()))[-1][2:] == (0, [BODY, BODY])


