"""The local library: documents and fingerprints in SQLite, sentence embeddings in FAISS."""
import io
import os
import re
import sqlite3
import threading
from hashlib import blake2b
from pathlib import Path

import docx
import faiss
import numpy as np
import pypdf

from plagiarism.models import DIM, embed

GRAM, WINDOW = 5, 4  # any shared run of GRAM + WINDOW - 1 = 8 words is always found
COLLECTION = Path.home() / ".ai-checker" / "collection"  # several GB, so not in a folder that OneDrive uploads
MIN_WORDS = 6        # shorter sentences ("He agreed.") are too common to call reworded

WORD = re.compile(r"\w+")
SENTENCE = re.compile(
    r"\S.*?(?:(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bSt)(?<!\bvs)(?<!\bal)(?<!\be\.g)(?<!\bi\.e)(?<!\b[A-Z])"
    r"[.!?][\"'”’)\]]*(?=\s+[\"'“‘(\[]?[A-Z0-9]|\s*$)|(?=\n\s*\n)|\s*$)", re.S)

SCHEMA = """
create table if not exists documents(id integer primary key, title text not null, link text, license text, text text);
create table if not exists sentences(id integer primary key, document integer, start integer, end integer);
create table if not exists fingerprints(hash integer, document integer, position integer,
    primary key(hash, document, position)) without rowid;
"""


def words(text):
    """(lowercase word, start, end) for every word."""
    return [(m.group().lower(), *m.span()) for m in WORD.finditer(text)]


def sentences(text):
    return [m.span() for m in SENTENCE.finditer(text)]


def winnow(tokens):
    """Winnowing: hash every GRAM words and keep the smallest hash in each WINDOW. Returns {position: hash}."""
    grams = [int.from_bytes(blake2b(" ".join(tokens[i:i + GRAM]).encode(), digest_size=7).digest())
             for i in range(len(tokens) - GRAM + 1)]
    kept = {}
    for i in range(max(len(grams) - WINDOW + 1, min(len(grams), 1))):
        window = grams[i:i + WINDOW]
        at = i + max(j for j, h in enumerate(window) if h == min(window))
        kept[at] = grams[at]
    return kept


def prepare(text):
    """What a library stores about a text: (start, end) of its longer sentences, and (hash, start) of its fingerprints."""
    found = words(text)
    spans = [(a, b) for a, b in sentences(text) if len(words(text[a:b])) >= MIN_WORDS]
    return spans, [(h, found[i][1]) for i, h in winnow([w for w, _, _ in found]).items()]


def unwrap(pages):
    """Join the lines of PDF pages back into paragraphs. A clearly short line ends its paragraph.

    shortcut: running headers stay in the text. Drop lines that repeat on every page if they get in the way.
    """
    lines = [line.strip() for page in pages for line in page.split("\n")]
    lines = [line for line in lines if not re.fullmatch(r"(?:page )?\d+(?: ?(?:of|/) ?\d+)?", line, re.I)]  # page numbers
    lengths = sorted(len(line) for line in lines if line)
    width = lengths[len(lengths) * 9 // 10] if lengths else 0
    out, new = [], True
    for line in lines:
        if line and (new or line[0] in "•▪◦●○"):
            out.append(line)
        elif line and re.search(r"\w-$", out[-1]):
            out[-1] = out[-1][:-1] + line  # a word split across lines
        elif line:
            out[-1] += " " + line
        new = not line or len(line) < 0.8 * width
    return "\n\n".join(out)


