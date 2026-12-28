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


def unrelated_texts(df, part):
    """Texts of `part`, without second reports of a story or excerpts of a book that the library also holds."""
    where = defaultdict(set)
    for i, text in df[df.part != part].text.items():
        for p in phrases(text):
            where[p].add(i)
    out = []
    for text in df[df.part == part].text:
        mine = phrases(text)
        shared = Counter(i for p in mine for i in where.get(p, ()))
        if max(shared.values(), default=0) < 0.02 * len(mine):
            out.append(text)
    return out


def build(folder, df, unrelated):
    library, ids = Library(folder), {}
    for i, text in df[df.part != unrelated].text.items():
        ids[i] = library.add(f"Source {i}", text, save=False)
    return library, ids


def full(spans, text):
    return [(a, b) for a, b in spans if len(words(text[a:b])) >= MIN_WORDS]


def run(sources, unrelated, built_in=()):
    """Yield (kind of sentence, found, right source named). The right source has to win against `built_in` too."""
    df, rng = pd.read_parquet(DATA), random.Random(0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        library, ids = build(folder, df, unrelated)

        def right(r):
            return r["kind"] and r["source"]["title"] == f"Source {i}" and r["source"]["document"] == ids[i]
        hosts = unrelated_texts(df, unrelated)
        for i, row in df[df.part == sources].iterrows():
            for r in check(library, row.reworded, collection=built_in)["sentences"]:
                if len(words(row.reworded[r["start"]:r["end"]])) >= MIN_WORDS:
                    yield f"reworded by a {row.by}", r["kind"], right(r)
            a, b = rng.choice(full(sentences(row.text), row.text) or [(0, len(row.text))])
            host = rng.choice(hosts)
            cut = rng.choice(sentences(host))[1]
            text = f"{host[:cut]} {row.text[a:b]} {host[cut:]}"
            at = cut + 1
            hits = [r for r in check(library, text, collection=built_in)["sentences"] if r["start"] < at + b - a and r["end"] > at]
            top = max(hits, key=lambda r: min(r["end"], at + b - a) - max(r["start"], at))
            yield "exact", top["kind"], top["kind"] == "exact" and right(top)
        for host in hosts:
            for r in check(library, host, collection=built_in)["sentences"]:
                if len(words(host[r["start"]:r["end"]])) >= MIN_WORDS:
                    yield "unrelated", r["kind"], bool(r["kind"])
        library.db.close()


def report(rows):
    d = pd.DataFrame(rows, columns=["planted", "kind", "hit"])
    d["hit"] = d.hit.fillna(False).astype(bool)
    d["group"] = d.planted.str.replace(r" by a .*", "", regex=True)
    out = []
    for name, g in [*d.groupby("group"), *d[d.group != d.planted].groupby("planted")]:
        k, n = int(g.hit.sum()), len(g)
        out.append((name, n, k / n, *interval(k, n)))
    return pd.DataFrame(out, columns=["sentences", "n", "rate", "low", "high"]).set_index("sentences")


if __name__ == "__main__":
    if not DATA.exists():
        fetch()
    r = report(run(sources=2, unrelated=3, built_in=collection()))
    targets = {"exact": r.rate["exact"] >= 0.95, "reworded": r.rate["reworded"] >= 0.70,
               "unrelated": r.rate["unrelated"] < 0.02}
    print(r.map(lambda v: v if v > 1 else f"{v:.1%}").to_string())
    print("\nTargets: exact 95%+, reworded 70%+, unrelated under 2%")
    print({k: "PASS" if v else "MISSED" for k, v in targets.items()})
