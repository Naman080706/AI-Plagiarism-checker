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


