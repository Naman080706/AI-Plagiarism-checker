"""Web page and API. Everything runs on this computer.

python -m uvicorn app.main:app
"""
import base64
import json
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

os.environ["HF_HUB_OFFLINE"] = "1"  # before any model code loads: the running app makes no outside calls

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from starlette.middleware.trustedhost import TrustedHostMiddleware  # noqa: E402

from detector.model import MIN_WORDS, Detector, label, windows  # noqa: E402
from humanizer.document import open_document  # noqa: E402
from humanizer.rewrite import humanize  # noqa: E402
from plagiarism.check import check  # noqa: E402
from plagiarism.library import Library, collection, read_file  # noqa: E402

DATA = Path("data")
MAX_FILE = 50_000_000  # bytes

busy = threading.Lock()  # the tokenizers fail when two requests use them at once
state = {}


@asynccontextmanager
async def start(app):
    model = DATA / "models" / "detector"
    if (model / "metrics.json").exists():
        state["metrics"] = json.loads((model / "metrics.json").read_text())
        state["detector"] = Detector(model)
    state["library"], state["built_in"] = Library(DATA), collection()
    yield
    for library in (state["library"], *state["built_in"]):
        library.db.close()
    state.clear()


app = FastAPI(title="AI and plagiarism checker", lifespan=start)
# Stops other websites from reading the library through a domain that points at this computer.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

Text = Annotated[str, Field(min_length=1, max_length=300_000)]


class TextRequest(BaseModel):
    text: Text


class PlagiarismRequest(BaseModel):
    text: Text
    exclude: bool = False


def need_detector():
    if "detector" not in state:
        raise HTTPException(503, "The detector model is missing. Unzip detector-model.zip into data/models/detector.")
    return state["detector"], state["metrics"]


def read_upload(file):
    data = file.file.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise HTTPException(413, f"Files can be at most {MAX_FILE // 1_000_000} MB.")
    return data


@app.get("/")
def page():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/metrics")
def metrics():
    """Error rates measured on test texts."""
    return need_detector()[1]


@app.post("/detect")
def detect(request: TextRequest):
    detector, m = need_detector()
    limits = {"t_ai": m["t_ai"], "t_human": m["t_human"]}
    if len(request.text.split()) < MIN_WORDS:
        return {"label": "Can't tell", "score": None, "parts": [], **limits,
                "reason": f"Texts under {MIN_WORDS} words are too short to judge."}
    with busy:
        scores = detector.scores([request.text])[0]
    # shortcut: parts are 350 words, so a shorter text is one part. Score smaller pieces if that is too coarse.
    parts = [{"start": a, "end": b, "score": s, "label": label(s, **limits)}
             for (a, b), s in zip(windows(request.text), scores)]
    score = sum(scores) / len(scores)
    return {"label": label(score, **limits), "score": score, "parts": parts, **limits, "reason": None}


@app.post("/text")
def text_of_file(file: Annotated[UploadFile, File()]):
    """The text of a PDF, DOCX or TXT file, to check it."""
    try:
        return {"text": read_file(file.filename, read_upload(file))}
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/library")
def documents():
    return {"built_in": sum(part.size for part in state["built_in"]), "documents": state["library"].documents()}


@app.post("/library")
def add_document(file: Annotated[UploadFile, File()], title: Annotated[str, Form(max_length=300)] = "",
                 link: Annotated[str, Form(max_length=2000)] = "", license: Annotated[str, Form(max_length=300)] = ""):
    if link and not re.match(r"https?://", link):
        raise HTTPException(422, "The link must start with http:// or https://")
    data = read_upload(file)
    try:
        text = read_file(file.filename, data)
        with busy:
            return {"id": state["library"].add(title.strip() or Path(file.filename).stem, text, link, license)}
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/plagiarism")
def plagiarism(request: PlagiarismRequest):
    with busy:
        return check(state["library"], request.text, request.exclude, state["built_in"])


def rewriting(paragraphs, locked=(), save=None, name=None):
    """Streams one JSON line per piece, because a long document takes minutes, then one with the result."""
    detector, m = need_detector()
    if sum(len(p.split()) for p in paragraphs) < MIN_WORDS:
        raise HTTPException(422, f"Rewriting needs at least {MIN_WORDS} words.")

    def lines():
        steps = humanize(paragraphs, detector, locked)
        while True:
            with busy:  # let other checks in between pieces
                step = next(steps, None)
            if step is None:
                break
            done, pieces, changed, new = step
            yield json.dumps({"done": done, "pieces": pieces}) + "\n"
        with busy:
            scores = [sum(p) / len(p) for p in detector.scores([" ".join(paragraphs), " ".join(new)])]
        before, after = ({"label": label(s, m["t_ai"], m["t_human"]), "score": s} for s in scores)
        file = save and {"name": name, "data": base64.b64encode(save(new)).decode()}
        yield json.dumps({"text": "\n\n".join(new), "pieces": pieces, "changed": changed, "before": before,
                          "after": after, "file": file}) + "\n"
    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.post("/humanize")
def humanize_text(request: TextRequest):
    return rewriting([p for p in request.text.split("\n") if p.strip()])


@app.post("/humanize/file")
def humanize_file(file: Annotated[UploadFile, File()]):
    """The same, for a PDF, DOCX or TXT file. The last line holds the finished file."""
    path = Path(file.filename)
    try:
        return rewriting(*open_document(file.filename, read_upload(file)), f"{path.stem} (rewritten){path.suffix}")
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
