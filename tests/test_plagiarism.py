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
    monkeypatch.setattr(checker, "MIN_SAME", 4.1)  # suits these made-up scores, whatever the real one is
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


def test_neighbours_from_the_same_spot_count_as_evidence(library, monkeypatch):
    first, second = "That spring the river flooded a lower town.", "At the old bridge Dr. Smith measured 4.5 metres."
    monkeypatch.setattr(checker, "entailment", lambda a, b: [0.0] * len(a))
    alone = 2 * float(fake_embed([first])[0] @ fake_embed([SOURCE.split(". ")[0]])[0]) + checker.RARE * 6
    monkeypatch.setattr(checker, "MIN_SAME", alone + 0.1)
    assert checker.check(library, first)["sentences"][0]["kind"] is None
    assert checker.check(library, f"{first} {second}")["sentences"][0]["kind"] == "reworded"


def test_exclusions_drop_quotes_and_references(library):
    quote = SOURCE.split(". ")[0]
    text = f'{OTHER} "{quote}."\n\nReferences\n\n{quote}.'
    assert checker.check(library, text)["matched_words"] == 28
    r = checker.check(library, text, exclude=True)
    assert (r["percent"], r["words"], r["message"]) == (0.0, 15, "No match found in your library")


def test_wikipedia_articles_lose_tables_marks_and_references(monkeypatch):
    text = "# Ash\nAsh fell. [ 18 ] It was grey.\n\n## Years\n| a | b |\n|---|---|\nMore ash.\n\n## References\n[1] x\n"
    monkeypatch.setattr(builder, "vital", set)
    monkeypatch.setattr(builder, "key_articles", lambda n: [{"title": "Ash", "url": "u", "text": text}] if n < 2 else [])
    assert list(builder.wikipedia()) == [
        ("Wikipedia: Ash", "u", "CC BY-SA 4.0", "Ash\nAsh fell.  It was grey.\n\nYears\nMore ash.\n")]


def test_built_in_collection_is_searched_too(library, tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "embed", fake_embed)
    monkeypatch.setattr(builder, "PART", 3)
    monkeypatch.setattr(builder, "COMMON", 2)
    everyday = "At the end of the day we all want to go home."
    docs = iter([("Volcano", "https://example.org/v", "CC0", "Ash fell. The volcano covered three nearby villages in grey ash."),
                 *((f"Diary {n}", "", "", f"{everyday} Entry number {n} is about something else.") for n in range(3))])
    with ThreadPoolExecutor(1) as workers:
        builder.build(tmp_path / "built in" / "00", docs, workers)
    built_in = lib.collection(tmp_path / "built in")
    text = f"The volcano covered three nearby villages in grey ash. {OTHER} {SOURCE.split('. ')[0]}. {OTHER}"
    r = checker.check(library, text, collection=built_in)
    assert [s["kind"] and s["source"]["title"] for s in r["sentences"]] == ["Volcano", None, "Flood report", None]
    assert built_in[0].size == 4 and checker.exact_runs(built_in[0], lib.words(everyday)) == []
    built_in[0].db.close()


def test_empty_text_and_empty_library(tmp_path):
    empty = lib.Library(tmp_path / "new")
    assert checker.check(empty, "")["percent"] == 0.0
    assert checker.check(empty, OTHER)["message"] == "No match found in your library"
    empty.db.close()


def test_library_survives_a_restart_and_stores_a_text_once(library, tmp_path):
    assert library.add("Same again", SOURCE) == 1
    again = lib.Library(tmp_path)
    assert len(again.documents()) == 1 and again.index.ntotal == library.index.ntotal == 2
    again.db.close()


def test_files_become_text():
    d, out = docx.Document(), io.BytesIO()
    d.add_paragraph("Hello from Word")
    d.save(out)
    assert "Hello from Word" in lib.read_file("a.DOCX", out.getvalue())
    assert lib.read_file("a.txt", "\ufeffcaf\u00e9".encode()) == "caf\u00e9"
    stream = b"BT /F1 12 Tf 72 720 Td (Hello from a PDF) Tj ET"
    pdf = (b"%%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
           b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1<</Type/Font"
           b"/Subtype/Type1/BaseFont/Helvetica>>>>>>>>endobj\n4 0 obj<</Length %d>>stream\n%s\nendstream endobj\n"
           b"trailer<</Root 1 0 R>>\nstartxref\n0\n%%%%EOF" % (len(stream), stream))
    assert "Hello from a PDF" in lib.read_file("a.pdf", pdf)
    with pytest.raises(ValueError):
        lib.read_file("a.exe", b"")
    for name in ("broken.pdf", "broken.docx"):
        with pytest.raises(ValueError, match="could not be read"):
            lib.read_file(name, b"not really a document")


def test_unusable_files_say_what_to_do():
    for name, hint in (("scan.txt", "OCR"), ("old.doc", ".docx")):
        with pytest.raises(ValueError, match=hint):
            lib.read_file(name, b" ")


def test_pdf_lines_become_paragraphs():
    long = "words that fill the whole width of one printed line"
    pages = [f"My title\n{long}\n{long} hyphen-\nated {long}\nshort end.\n{long}\n1 / 2", f"{long}\nthe end.\n• {long}\n• {long}"]
    assert lib.unwrap(pages).split("\n\n") == [
        "My title", f"{long} {long} hyphenated {long} short end.", f"{long} {long} the end.",
        f"• {long}", f"• {long}"]
