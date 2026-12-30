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
from humanizer.document import new_docx, open_document, save_pdf  # noqa: E402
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


@pytest.mark.parametrize("original, rewrite, added", [
    ("The kids left early.", "Kids left, yeah, and that\u2019s it so y\u2019all know.", 2),
    ("It was a cool day.", "The day was cool.", 0),
    ("Take hypertension seriously.", "There is no way you know hyperlinks and screwdrivers.", 0),
])
def test_only_slang_the_original_does_not_have_counts(original, rewrite, added):
    assert h.slang(original, rewrite) == pytest.approx(100 * added / len(rewrite.split()))


def test_added_slang_costs_more_than_the_detector_gains(fake_models):
    clean, slangy = "Nobody in the quiet room wanted to speak.", "Nobody wanted to speak, yeah."
    assert h.choose(BODY, [slangy, clean], Detector()) == (clean, 2)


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


def test_mostly_copied_rewrites_are_dropped():
    new = "Nobody in the silent room felt like saying a word."
    assert h.restore([BODY], [False], BODY.replace("speak", "talk")) is None
    assert h.restore([BODY], [False], new) == [new]
    assert h.restore([TEXT, BODY], [True, False], f"{TEXT}\n\n{new}") == [TEXT, new]  # paragraphs that must stay do not count
    quote = '"we were not ready for so much rain at once"'
    assert h.copied(f"Ada said {quote}.", f"According to Ada, {quote}.") == 0


def test_word_file_keeps_everything_but_the_words(fake_models):
    source = docx.Document()
    source.add_heading("A quiet Title", 1)
    p = source.add_paragraph("The room was ")
    p.add_run("quiet").bold = True
    p.add_run(" and nobody wanted to speak.").italic = True
    source.add_table(1, 1).cell(0, 0).text = "quiet cell"
    linked = source.add_paragraph(BODY)
    linked.add_run().add_break()
    data = io.BytesIO()
    source.save(data)
    paragraphs, locked, save = open_document("essay.docx", data.getvalue())
    assert locked == {2}
    result = docx.Document(io.BytesIO(save(list(h.humanize(paragraphs, Detector(), locked))[-1][3])))
    assert [q.text.strip() for q in result.paragraphs] == ["A quiet Title", BODY.replace("quiet", "silent"), BODY]
    assert result.paragraphs[0].style.name == "Heading 1" and result.paragraphs[1].runs[0].italic
    assert result.tables[0].cell(0, 0).text == "quiet cell"


def test_pdf_comes_back_as_a_readable_word_file_and_pdf(fake_models):
    text = ["A quiet Title", " ".join([BODY] * 12), "Ōmiwa & <b>sons</b> kept the quiet shop open for many years."]
    paragraphs, locked, save = open_document("essay.pdf", save_pdf(text))
    assert paragraphs == text
    new = list(h.humanize(paragraphs, Detector(), locked))[-1][3]
    for name, data in (("x.docx", save(new)), ("x.pdf", save_pdf(new))):
        assert open_document(name, data)[0] == [text[0], *(t.replace("quiet", "silent") for t in text[1:])]


def test_control_characters_do_not_spoil_the_word_file():
    paragraphs = docx.Document(io.BytesIO(new_docx(["A\x00 Title", "It\x01 rained."]))).paragraphs
    assert [(p.text, p.style.name) for p in paragraphs] == [("A Title", "Heading 2"), ("It rained.", "Normal")]


def test_training_pairs_prefer_human_and_correct_rewrites():
    m = pd.DataFrame([("A", 9.0, True, "best"), ("A", 11.0, True, "worst"), ("A", 10.0, True, "middle"),
                      ("A", 8.0, False, "wrong"), ("B", 9.0, False, "wrong"), ("C", 9.0, True, "only")],
                     columns=["source", "cost", "passed", "rewrite"]).assign(text="t")
    assert train.pairs(m) == [("t", "best", "worst"), ("t", "best", "wrong")]


def test_a_round_that_wins_with_slang_is_not_the_best(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "OUT", tmp_path)
    monkeypatch.setattr(train, "DETECTOR", tmp_path)
    (tmp_path / "metrics.json").write_text('{"t_ai": 10}')
    for r, score, slang in ((0, 12.0, 0.0), (1, 6.0, 0.1), (2, -5.0, 3.0)):
        pd.DataFrame([("A", score, slang, True), ("A", 1.0, 0.0, False), ("B", 12.0, 0.0, False)],
                     columns=["source", "score", "slang", "passed"]).assign(split="val").to_parquet(tmp_path / f"{r}-0.parquet")
    rounds = [train.summary(r) for r in range(3)]
    assert [s["not_called_ai"] for s in rounds] == [0, 0.5, 0.5] and [s["cost"] for s in rounds] == [12, 9.5, 18.5]
    assert train.best(rounds) == 1 and train.best(rounds[:1]) == 0


def test_marks_put_headings_back_and_keep_failed_rewrites(fake_models):
    m = train.mark(f"A quiet Title\n{BODY}", [f"Another\n\n{BODY.replace('quiet', 'silent')}", "one line only"], Detector())
    assert list(m.passed) == [True, False]
    assert m.rewrite[0] == "A quiet Title\n\n" + BODY.replace("quiet", "silent") and m.rewrite[1] == "one line only"


def test_texts_that_do_not_fit_together_are_written_in_smaller_groups(monkeypatch):
    class Tokenizer:
        def apply_chat_template(self, chats, **_):
            ids = torch.tensor([[int(c[0]["content"][-1])] for c in chats])
            return type("Batch", (dict,), {"to": lambda self, device: self})(input_ids=ids)

        def batch_decode(self, ids, **_):
            return [f"{i}" for i in ids[:, 0].tolist()]

    class Model:
        device, sizes = "cpu", []

        def generate(self, input_ids, num_return_sequences, **_):
            self.sizes.append(len(input_ids))
            if len(input_ids) > 2:
                raise torch.OutOfMemoryError
            return input_ids.repeat_interleave(num_return_sequences, 0).repeat(1, 2)

    monkeypatch.setattr(h, "writer", lambda trained: (Tokenizer(), Model()))
    assert h.write_batch(list("12345"), n=2) == [[i, i] for i in "12345"]
    assert Model.sizes == [5, 2, 3, 1, 2]


@pytest.mark.parametrize("fails, kept", [(None, 2), ("2", 1)])
def test_a_broken_run_goes_on_and_keeps_the_best_round(monkeypatch, tmp_path, fails, kept):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "ROUNDS", 2)
    monkeypatch.setattr(train.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(train, "summary", lambda r: {"round": r, "cost": -r})
    (train.OUT / "1").mkdir(parents=True)  # round 0 is written and the first training is done
    for done in ("0-0.parquet", "1/adapter_config.json"):
        (train.OUT / done).touch()
    calls = []

    def call(*commands):
        for command, _ in commands:
            step = command[command.index("humanizer.train") + 1:]
            calls.append(" ".join(step[:2]))
            if step[0] == "dpo":
                (train.OUT / str(int(step[1]) + 1)).mkdir()
                (train.OUT / str(int(step[1]) + 1) / "adapter_config.json").touch()
            elif step[1] == fails:
                return False
        return True
    monkeypatch.setattr(train, "call", call)
    train.run()
    assert calls == ["write 1", "dpo 1", "write 2"]
    assert train.best(train.json.loads((train.KEPT / "rounds.json").read_text())) == kept
    assert (train.KEPT / "adapter_config.json").exists()
