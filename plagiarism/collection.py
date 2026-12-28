"""Make the built-in collection that texts are compared with: key Wikipedia articles and open textbooks.

python -m plagiarism.collection    downloads the sources, then needs about an hour with a GPU.
It can be stopped and started again: finished downloads and parts are kept.
"""
import gzip
import json
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import batched, chain, count, islice

import faiss
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from plagiarism.library import COLLECTION, Library, collection, prepare
from plagiarism.models import DIM, embed

DOWNLOADS = COLLECTION.with_name("downloads")
WIKIPEDIA = ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa", "20231101.en/train-{:05}-of-00041.parquet")
FILES = 0, 9, 16, 36, 37, 38, 39, 40  # these 8 of the 41 files hold about 42,000 of the articles in VITAL
BOOKS = [("common-pile/libretexts_filtered", "70388bca52b4a93515e14b1d56618fd7944988fd", "libretexts-0000.json.gz"),
         ("common-pile/pressbooks_filtered", "1a1d3b50d77f834370f8eb4c0d174668dd1676bb", "pressbooks-0000.json.gz"),
         ("common-pile/oercommons_filtered", "506b6159dadcbc0dc67611cea024eedb04232fb2", "oercommons-0000.json.gz")]
API = "https://en.wikipedia.org/w/api.php?"
VITAL = "Category:All Wikipedia vital articles"  # about 50,000, chosen by Wikipedia's editors
ENDING = re.compile(r"\n\s*(?:See also|Notes|References|Citations|Sources|Bibliography|Further reading|External links)\s*\n")

PART = 1_000_000  # sentences. Making a part takes about 1 GB of memory
CHUNK = 50_000    # sentences given to the embedding model at a time
TRAIN = 200_000   # sentences that set up the search index
COMMON = 20       # a run of words in more places than this is an everyday phrase, not a copy


def download(repo, revision, name):
    return hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=DOWNLOADS)


def vital():
    """Titles of Wikipedia's most important articles. Slow: Wikipedia allows about 10 requests in 45 seconds."""
    path = DOWNLOADS / "vital.json"
    if not path.exists():
        titles, more = [], {}
        while True:
            query = {"action": "query", "format": "json", "list": "categorymembers", "cmtitle": VITAL, "cmlimit": 500,
                     "cmprop": "title", **more}
            request = urllib.request.Request(API + urllib.parse.urlencode(query), headers={"User-Agent": "library-builder/1.0"})
            try:
                r = json.load(urllib.request.urlopen(request, timeout=60))
            except urllib.error.HTTPError as e:
                if e.code != 429:
                    raise
                time.sleep(int(e.headers.get("Retry-After") or 45))
                continue
            titles += [m["title"].removeprefix("Talk:") for m in r["query"]["categorymembers"]]
            more = r.get("continue")
            if not more:
                break
            time.sleep(4.5)
        path.write_text(json.dumps(titles))
    return set(json.loads(path.read_text()))


def wikipedia():
    wanted = vital()
    repo, revision, name = WIKIPEDIA
    for n in FILES:
        for batch in pq.ParquetFile(download(repo, revision, name.format(n))).iter_batches(1000, columns=["title", "url", "text"]):
            for row in batch.to_pylist():
                if row["title"] in wanted:
                    yield f"Wikipedia: {row['title']}", row["url"], "CC BY-SA 4.0", ENDING.split(row["text"])[0]


def textbooks():
    for book in BOOKS:
        with gzip.open(download(*book), "rt", encoding="utf-8") as f:
            for row in map(json.loads, f):
                m = row["metadata"]
                cc = re.search(r"licenses/([a-z-]+)/([\d.]+)", m["license"])
                license = f"CC {cc[1].upper()} {cc[2]}" if cc else m["license"].split(" - https")[0]
                yield m["title"] or row["text"].split("\n")[0], m["url"], license, row["text"]


