"""Plant copies in unrelated texts and count what the checker finds.

python -m plagiarism.evaluate
"""
import io
import json
import random
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from detector.evaluate import interval
from plagiarism.check import check
from plagiarism.library import MIN_WORDS, Library, collection, sentences, words

DATA = Path("data/plagiarism_eval.parquet")
RAID = "https://datasets-server.huggingface.co/filter?"
WEBIS = "https://zenodo.org/api/records/3251771/files/Webis-CPC-11.zip/content"


def raid_rows(job):
    attack, domain, offset = job
    query = urllib.parse.urlencode({
        "dataset": "liamdugan/raid", "config": "raid", "split": "train", "offset": offset, "length": 100,
        "where": f"\"model\"='human' AND \"attack\"='{attack}' AND \"domain\"='{domain}'"})
    for wait in (3, 10, 30, None):
        try:
            return [r["row"] for r in json.load(urllib.request.urlopen(RAID + query, timeout=90))["rows"]]
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


def fetch():
    """Human texts with a reworded copy: RAID (reworded by a machine) and Webis-CPC-11 (reworded by people)."""
    jobs = [(a, d, o) for a in ("none", "paraphrase") for d in ("news", "books", "abstracts") for o in (0, 100, 200)]
    with ThreadPoolExecutor(6) as pool:
        r = pd.DataFrame([row for rows in pool.map(raid_rows, jobs) for row in rows])
    both = r[r.attack == "none"].merge(r[r.attack == "paraphrase"], on="source_id")
    raid = pd.DataFrame({"by": "machine", "text": both.generation_x, "reworded": both.generation_y})
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(WEBIS, timeout=300).read()))
    rows = []
    for name in sorted(n for n in z.namelist() if n.endswith("-metadata.txt")):
        if "Paraphrase: Yes" in z.read(name).decode("utf-8", "replace"):
            a, b = (z.read(name.replace("metadata", k)).decode("utf-8", "replace") for k in ("original", "paraphrase"))
            if 40 <= len(a.split()) <= 250:
                rows.append(("person", a, b))
    webis = pd.DataFrame(rows, columns=raid.columns).drop_duplicates("text").sample(900, random_state=0)
    df = pd.concat([raid, webis], ignore_index=True)
    # 0, 1: sources and unrelated texts for tuning. 2, 3: the same for the final measurement.
    df["part"] = df.text.map(lambda t: zlib.crc32(t.encode()) % 4)
    DATA.parent.mkdir(exist_ok=True)
    df.to_parquet(DATA)


def phrases(text):
    tokens = [w for w, _, _ in words(text)]
    return {tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)}


