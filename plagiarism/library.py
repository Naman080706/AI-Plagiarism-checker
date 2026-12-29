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


def read_file(name, data):
    """Text of an uploaded PDF, DOCX or TXT file."""
    kind = Path(name).suffix.lower()
    if kind == ".doc":
        raise ValueError("This is the old Word format. Open it in Word, save it as .docx, then use that file.")
    if kind not in (".pdf", ".docx", ".txt"):
        raise ValueError("Only PDF, DOCX and TXT files can be used.")
    try:
        if kind == ".docx":
            text = "\n\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
        elif kind == ".pdf":
            text = unwrap([page.extract_text() for page in pypdf.PdfReader(io.BytesIO(data)).pages])
        else:
            text = data.decode("utf-8-sig", errors="replace")
    except Exception as e:  # both parsers raise many kinds of error on damaged or locked files
        raise ValueError(f"{name} could not be read. It may be damaged or password-protected.") from e
    if not words(text):
        raise ValueError("No readable text found. A scanned PDF needs text recognition (OCR) first.")
    return text


class Library:
    def __init__(self, folder, fixed=False):
        """fixed: never added to. Its search index stays on disk, and SQLite skips file locks, which are slow."""
        self.lock = threading.RLock()
        self.vectors = Path(folder, "library.faiss")
        self.vectors.parent.mkdir(parents=True, exist_ok=True)
        file = Path(folder, "library.db").resolve().as_uri() + ("?immutable=1" if fixed else "")
        self.db = sqlite3.connect(file, uri=True, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.index = (faiss.read_index(str(self.vectors), faiss.IO_FLAG_MMAP_IFC if fixed else 0) if self.vectors.exists()
                      else faiss.IndexIDMap2(faiss.IndexFlatIP(DIM)))

    @property
    def size(self):
        return self.db.execute("select max(id) from documents").fetchone()[0] or 0

    def documents(self):
        with self.lock:
            rows = self.db.execute("select id, title, link, license from documents order by title").fetchall()
        return [dict(zip(("id", "title", "link", "license"), r)) for r in rows]

    def add(self, title, text, link="", license="", save=True):
        """Add one document and return its id. The same text is only stored once. save=False: call save() yourself."""
        if len(words(text)) < MIN_WORDS:
            raise ValueError(f"The text needs at least {MIN_WORDS} words.")
        spans, prints = prepare(text)
        vectors = embed([text[a:b] for a, b in spans])
        with self.lock:
            old = self.db.execute("select id from documents where text = ?", (text,)).fetchone()
            if old:
                return old[0]
            with self.db:  # one transaction: a failure below leaves no half-added document
                doc = self.db.execute("insert into documents(title, link, license, text) values(?, ?, ?, ?)",
                                      (title, link, license, text)).lastrowid
                ids = [self.db.execute("insert into sentences(document, start, end) values(?, ?, ?)",
                                       (doc, a, b)).lastrowid for a, b in spans]
                self.db.executemany("insert into fingerprints values(?, ?, ?)",
                                    [(h, doc, at) for h, at in prints])
                if ids:
                    self.index.add_with_ids(vectors, np.array(ids, dtype="int64"))
                    if save:
                        self.save()
            return doc

    def save(self):
        """Write the FAISS index. It rewrites the whole file, so big imports should call it once at the end."""
        faiss.write_index(self.index, str(self.vectors) + ".tmp")
        os.replace(str(self.vectors) + ".tmp", self.vectors)


def collection(folder=COLLECTION):
    """The built-in sources, in parts. Empty until plagiarism/collection.py has made them."""
    return [Library(p.parent, fixed=True) for p in sorted(folder.glob("[0-9][0-9]/library.faiss"))]
