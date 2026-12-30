import base64
import json
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))

from app import main  # noqa: E402
from humanizer import rewrite  # noqa: E402
from humanizer.document import save_pdf  # noqa: E402
from plagiarism import check as checker  # noqa: E402
from plagiarism import library as lib  # noqa: E402
from tests.test_plagiarism import SOURCE, fake_embed  # noqa: E402


class FakeDetector:
    def __init__(self, path):
        pass

    def scores(self, texts):
        return [[9.0 if "robot" in t[a:b] else -9.0 for a, b in main.windows(t)] for t in texts]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA", tmp_path)
    monkeypatch.setattr(main, "Detector", FakeDetector)
    monkeypatch.setattr(main, "collection", list)
    for module in (lib, checker):
        monkeypatch.setattr(module, "embed", fake_embed)
    monkeypatch.setattr(checker, "shared_rare", lambda a, b: 0.0)
    monkeypatch.setattr(checker, "entailment", lambda a, b: [0.0] * len(a))
    (tmp_path / "models" / "detector").mkdir(parents=True)
    (tmp_path / "models" / "detector" / "metrics.json").write_text(json.dumps({"t_ai": 5, "t_human": -5}))
    return tmp_path


@pytest.fixture
def client(folder):
    with TestClient(main.app, base_url="http://localhost") as c:
        yield c


def test_detect_labels_the_text_and_each_part(client):
    text = "robot " * 350 + "person " * 350
    r = client.post("/detect", json={"text": text}).json()
    assert (r["label"], r["score"]) == ("Can't tell", 0.0)
    assert [p["label"] for p in r["parts"]] == ["Likely AI", "Likely human"]
    assert text[r["parts"][1]["start"]:r["parts"][1]["end"]].startswith("person")


def test_short_text_is_never_judged(client):
    r = client.post("/detect", json={"text": "robot " * 99}).json()
    assert (r["label"], r["score"], r["parts"]) == ("Can't tell", None, []) and r["reason"]


def test_missing_model_gives_a_clear_error(client):
    main.state.pop("detector")
    r = client.post("/detect", json={"text": "robot"})
    assert r.status_code == 503 and "detector-model.zip" in r.json()["detail"]


def test_upload_then_find_the_copy(client):
    r = client.post("/library", files={"file": ("flood.txt", SOURCE.encode())}, data={"link": "https://example.org"})
    assert r.status_code == 200 and client.get("/library").json()["documents"][0]["title"] == "flood"
    r = client.post("/plagiarism", json={"text": SOURCE}).json()
    assert r["percent"] == 100.0 and r["sentences"][0]["source"]["link"] == "https://example.org"


def test_bad_uploads_are_refused(client):
    def upload(name, data, **form):
        return client.post("/library", files={"file": (name, data)}, data=form).status_code
    assert upload("a.exe", b"x") == 422
    assert upload("a.pdf", b"not a pdf") == 422
    assert upload("a.txt", SOURCE.encode(), link="javascript:alert(1)") == 422
    assert client.get("/library").json() == {"built_in": 0, "documents": []}


@pytest.fixture
def writer(monkeypatch):
    monkeypatch.setattr(rewrite, "write", lambda text: [text.replace("robot", "person")])
    monkeypatch.setattr(rewrite, "meaning", lambda a, new: [[(1.0, 0.0)]] * len(new))


ROBOT = "\n\n".join(["The robot walks to the shop while another robot buys the bread."] * 70)


def test_humanize_reports_progress_then_the_result(client, writer):
    lines = [json.loads(x) for x in client.post("/humanize", json={"text": ROBOT}).text.splitlines()]
    assert lines[:-1] == [{"done": n, "pieces": 2} for n in range(3)]
    r = lines[-1]
    assert (r["changed"], r["before"]["label"], r["after"]["label"]) == (2, "Likely AI", "Likely human")
    assert r["text"] == ROBOT.replace("robot", "person") and r["file"] is None
    assert client.post("/humanize", json={"text": "too short"}).status_code == 422


def test_humanize_a_file_returns_the_same_kind_of_file(client, writer):
    r = client.post("/humanize/file", files={"file": ("essay.pdf", save_pdf(ROBOT.split("\n\n")))})
    file = json.loads(r.text.splitlines()[-1])["file"]
    assert file["name"] == "essay (rewritten).pdf"
    assert "person walks" in lib.read_file(file["name"], base64.b64decode(file["data"]))
    assert client.post("/humanize/file", files={"file": ("a.docx", b"broken")}).status_code == 422


def test_text_of_a_file(client):
    r = client.post("/text", files={"file": ("essay.pdf", save_pdf([SOURCE]))})
    assert r.json() == {"text": SOURCE}
    assert client.post("/text", files={"file": ("old.doc", b"x")}).status_code == 422


def test_with_an_access_code_nothing_opens_without_it_and_nothing_is_stored(folder, monkeypatch):
    own = lib.Library(folder)
    own.add("mine", SOURCE)
    own.db.close()
    monkeypatch.setattr(main, "CODE", "s3cret")
    with TestClient(main.app, base_url="http://localhost") as visitor:
        for path in ("/", "/library", "/metrics"):
            assert visitor.get(path).status_code == visitor.get(path, auth=("x", "wrong")).status_code == 401
        assert visitor.post("/detect", json={"text": "robot"}).headers["www-authenticate"] == "Basic"
        visitor.auth = ("anyone", "s3cret")
        assert visitor.get("/").status_code == 200
        assert visitor.get("/library").json()["documents"] is None
        assert visitor.post("/library", files={"file": ("a.txt", SOURCE.encode())}).status_code == 403
        assert visitor.post("/plagiarism", json={"text": SOURCE}).json()["percent"] == 0
    assert lib.Library(folder).size == 1


def test_slow_answers_keep_the_connection_busy(client, writer, monkeypatch):
    monkeypatch.setattr(main, "PULSE", 0.01)
    monkeypatch.setattr(FakeDetector, "scores", lambda self, texts: time.sleep(0.1) or [[9.0]] * len(texts))
    r = client.post("/detect", json={"text": "robot " * 100})
    assert r.text.startswith("  ") and r.json()["label"] == "Likely AI"
    lines = client.post("/humanize", json={"text": ROBOT}).text.splitlines()
    assert lines[-1].startswith("  ") and json.loads(lines[-1])["changed"] == 2


def test_page_and_foreign_hosts(client):
    assert "<h1" in client.get("/").text
    assert client.get("/library", headers={"host": "evil.example"}).status_code == 400
