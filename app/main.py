"""Web page and API. Everything runs on this computer.

python -m uvicorn app.main:app

With ACCESS_CODE set it can be opened to a few people elsewhere: they need the code, and nothing they send is stored.
"""
import base64
import json
import os
import re
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

os.environ["HF_HUB_OFFLINE"] = "1"  # before any model code loads: the running app makes no outside calls

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.security import HTTPBasic, HTTPBasicCredentials  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from starlette.middleware.trustedhost import TrustedHostMiddleware  # noqa: E402

from detector.model import MIN_WORDS, Detector, label, windows  # noqa: E402
from humanizer.document import new_docx, open_document, save_pdf  # noqa: E402
from humanizer.rewrite import humanize  # noqa: E402
from plagiarism.check import check  # noqa: E402
from plagiarism.library import Library, collection, read_file  # noqa: E402

DATA = Path("data")
MAX_FILE = 50_000_000  # bytes
CODE = os.environ.get("ACCESS_CODE")
PULSE = 20  # seconds

busy = threading.Lock()  # the tokenizers fail when two requests use them at once
state = {}


@asynccontextmanager
async def start(app):
    model = DATA / "models" / "detector"
    if (model / "metrics.json").exists():
        state["metrics"] = json.loads((model / "metrics.json").read_text())
        state["detector"] = Detector(model)
    with TemporaryDirectory() as empty:  # visitors must not see or search the owner's own sources
        state["library"], state["built_in"] = Library(empty if CODE else DATA), collection()
        yield
        for library in (state["library"], *state["built_in"]):
            library.db.close()
    state.clear()


def guard(given: Annotated[HTTPBasicCredentials | None, Depends(HTTPBasic(auto_error=False))]):
    """The browser asks for the code itself. Any user name will do."""
    if CODE and not (given and secrets.compare_digest(given.password.encode(), CODE.encode())):
        raise HTTPException(401, "The access code is missing or wrong.", {"WWW-Authenticate": "Basic"})


app = FastAPI(title="AI and plagiarism checker", lifespan=start, dependencies=[Depends(guard)])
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


def alone(work):
    with busy:
        return work()


def waiting(work):
    """Do the work when no other is running. Sends spaces meanwhile: proxies close connections that stay silent."""
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(alone, work)
        while not wait([job], PULSE).done:
            yield " "
    return job.result()


def answer(work):
    def body():
        yield json.dumps((yield from waiting(work)))
    return StreamingResponse(body(), media_type="application/json")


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

    def work():
        scores = detector.scores([request.text])[0]
        # shortcut: parts are 350 words, so a shorter text is one part. Score smaller pieces if that is too coarse.
        parts = [{"start": a, "end": b, "score": s, "label": label(s, **limits)}
                 for (a, b), s in zip(windows(request.text), scores)]
        score = sum(scores) / len(scores)
        return {"label": label(score, **limits), "score": score, "parts": parts, **limits, "reason": None}
    return answer(work)


@app.post("/text")
def text_of_file(file: Annotated[UploadFile, File()]):
    """The text of a PDF, DOCX or TXT file, to check it."""
    try:
        return {"text": read_file(file.filename, read_upload(file))}
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/library")
def documents():
    return {"built_in": sum(part.size for part in state["built_in"]),
            "documents": None if CODE else state["library"].documents()}


@app.post("/library")
def add_document(file: Annotated[UploadFile, File()], title: Annotated[str, Form(max_length=300)] = "",
                 link: Annotated[str, Form(max_length=2000)] = "", license: Annotated[str, Form(max_length=300)] = ""):
    if CODE:
        raise HTTPException(403, "Sources cannot be added here, because nothing is stored.")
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
    return answer(lambda: check(state["library"], request.text, request.exclude, state["built_in"]))


def rewriting(paragraphs, locked=(), word=new_docx):
    """Streams one JSON line per piece, because a long document takes minutes, then one with the result and its files."""
    detector, m = need_detector()
    if sum(len(p.split()) for p in paragraphs) < MIN_WORDS:
        raise HTTPException(422, f"Rewriting needs at least {MIN_WORDS} words.")

    def lines():
        steps = humanize(paragraphs, detector, locked)
        while step := (yield from waiting(lambda: next(steps, None))):  # lets other checks in between pieces
            done, pieces, changed, new = step
            yield json.dumps({"done": done, "pieces": pieces}) + "\n"
        scores = yield from waiting(lambda: detector.scores([" ".join(paragraphs), " ".join(new)]))
        scores = [sum(p) / len(p) for p in scores]
        before, after = ({"label": label(s, m["t_ai"], m["t_human"]), "score": s} for s in scores)
        files = {kind: base64.b64encode(save(new)).decode() for kind, save in (("docx", word), ("pdf", save_pdf))}
        yield json.dumps({"text": "\n\n".join(new), "pieces": pieces, "changed": changed, "before": before,
                          "after": after, "files": files}) + "\n"
    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.post("/humanize")
def humanize_text(request: TextRequest):
    return rewriting([p for p in request.text.split("\n") if p.strip()])


@app.post("/humanize/file")
def humanize_file(file: Annotated[UploadFile, File()]):
    """The same, for a PDF, DOCX or TXT file. From a DOCX file, the Word file keeps everything but the body text."""
    try:
        return rewriting(*open_document(file.filename, read_upload(file)))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
