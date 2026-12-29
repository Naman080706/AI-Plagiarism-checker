"""Compare a text with the user's library and the built-in collection: exact copies by fingerprint, reworded copies by meaning."""
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from heapq import nlargest

from plagiarism.library import GRAM, MIN_WORDS, WINDOW, sentences, winnow, words
from plagiarism.models import embed, entailment, shared_rare

LEAST = GRAM + WINDOW - 1  # shortest run of copied words that counts
NEAREST = 5          # library sentences compared with each sentence
# A pair of sentences scores 2 * cosine + RARE * shared rare words + how far each implies the other (0 to 1)
# + NEARBY for each other sentence, 3 at most, that resembles the same spot in the same source.
# Cosine and meaning alone do not work: among millions of sentences every everyday sentence has a lookalike.
RARE, NEARBY = 0.4, 0.3
SPOT = 1500          # characters
MIN_SAME = 4.8       # set on the tuning half of plagiarism/evaluate.py and essays, for about 1.5% false matches
                     # against the whole collection

QUOTE = re.compile(r"“[^”]+”|\"[^\"\n]+\"")
REFERENCES = re.compile(r"^\s*(?:references|bibliography|works cited|reference list)\s*:?\s*$", re.I | re.M)


def exact_runs(library, text_words):
    """Runs of 8+ copied words: (first word, last word + 1, document, start, end of the source text)."""
    tokens, runs, seen, docs = [w for w, _, _ in text_words], [], {}, {}
    for i, h in sorted(winnow(tokens).items()):
        for doc, at, near in library.db.execute(
                "select document, position, substr(text, max(position - 299, 1), 900) from fingerprints "
                "join documents on documents.id = document where hash = ?", (h,)):
            near = f" {' '.join(w for w, _, _ in words(near))} "
            if not any(f" {' '.join(tokens[k:k + LEAST])} " in near for k in range(max(0, i - WINDOW + 1), i + 1)):
                continue  # a shorter run: too common to count, and reading all of its document would be slow
            if doc not in docs:
                docs[doc] = words(library.db.execute("select text from documents where id = ?", (doc,)).fetchone()[0])
            source = docs[doc]
            j = bisect_left(source, at, key=lambda w: w[1])
            if i < seen.get((doc, j - i), 0):
                continue  # inside a run already found
            a, b = i, i
            while b < len(tokens) and b + j - i < len(source) and tokens[b] == source[b + j - i][0]:
                b += 1
            while a > 0 and a + j - i > 0 and tokens[a - 1] == source[a - 1 + j - i][0]:
                a -= 1
            seen[doc, j - i] = b
            if b - a >= LEAST:
                runs.append((a, b, doc, source[a + j - i][1], source[b - 1 + j - i][2]))
    return runs


def candidates(libraries, texts):
    """For each text, the nearest sentences of all libraries as (cosine, (library, document), start, end, sentence)."""
    near, vectors = [[] for _ in texts], embed(texts)
    for library in libraries if texts else []:
        for row, cosines, ids in zip(near, *library.index.search(vectors, NEAREST)):
            row += [(float(c), library, int(i)) for c, i in zip(cosines, ids) if i >= 0]
    out = []
    for row in near:
        found = []
        for cosine, library, i in nlargest(NEAREST, row, key=lambda r: r[0]):
            doc, *place = library.db.execute(
                "select document, start, end, substr(text, start + 1, end - start) from sentences "
                "join documents on documents.id = document where sentences.id = ?", (i,)).fetchone()
            found.append((cosine, (library, doc), *place))
        out.append(found)
    return out


def excluded_spans(text):
    spans = [m.span() for m in QUOTE.finditer(text)]
    heads = list(REFERENCES.finditer(text))
    return spans + ([(heads[-1].start(), len(text))] if heads else [])


def check(library, text, exclude=False, collection=()):
    """Report on every sentence. `collection`: more libraries to compare with. `exclude` leaves quotations and the reference list out of the score."""
    text_words = words(text)
    skip = excluded_spans(text) if exclude else []
    counted = [not any(a <= s < b for a, b in skip) for _, s, _ in text_words]
    parts = []  # (start, end, word numbers that count)
    for a, b in sentences(text):
        parts.append((a, b, [k for k, (_, s, _) in enumerate(text_words) if a <= s < b and counted[k]]))
    with library.lock:
        libraries = [library, *collection]
        runs = [(x, y, (lib, doc), s, e) for lib in libraries for x, y, doc, s, e in exact_runs(lib, text_words)]
        report = [{"start": a, "end": b, "kind": None} for a, b, _ in parts]
        matched, unsure = set(), []
        for n, (a, b, nums) in enumerate(parts):
            copied, by_doc = set(), Counter()
            for x, y, doc, s, e in runs:
                hit = set(nums) & set(range(x, y))
                copied |= hit
                by_doc[doc, s, e] += len(hit)
            matched |= copied
            if nums and len(copied) >= len(nums) / 2:
                report[n] |= {"kind": "exact", "source": by_doc.most_common(1)[0][0]}
            elif len(nums) >= MIN_WORDS:
                unsure.append(n)
        mine = [text[slice(*parts[n][:2])] for n in unsure]
        pairs = [(n, a, b, 2 * cosine + RARE * shared_rare(a, b), source)
                 for n, a, near in zip(unsure, mine, candidates(libraries, mine)) for cosine, *source, b in near]
        pairs = [p for p in pairs if p[3] + 1 + 3 * NEARBY >= MIN_SAME]  # the slow steps below cannot save the others
        spots = defaultdict(set)
        for n, *_, (doc, start, _) in pairs:
            spots[doc].add((n, start))
        mine, theirs = [a for _, a, *_ in pairs], [b for _, _, b, *_ in pairs]
        best = {}
        for (n, a, b, score, source), x, y in zip(pairs, entailment(mine, theirs), entailment(theirs, mine)):
            others = {m for m, start in spots[source[0]] if m != n and abs(start - source[1]) <= SPOT}
            score += (x + y) / 2 + NEARBY * min(3, len(others))
            same = [w for w, _, _ in words(a)] == [w for w, _, _ in words(b)]
            best[n] = max(best.get(n, (0,)), (score, "exact" if same else "reworded", source), key=lambda b: b[0])
        for n, (score, kind, source) in best.items():
            if score >= MIN_SAME:
                report[n] |= {"kind": kind, "source": source}
                matched |= set(parts[n][2])
        for r in report:
            if r["kind"]:
                (lib, doc), s, e = r["source"]
                title, link, license, passage = lib.db.execute(
                    "select title, link, license, substr(text, ?, ?) from documents where id = ?",
                    (s + 1, e - s, doc)).fetchone()
                r["source"] = {"document": doc, "title": title, "link": link, "license": license, "text": passage}
    total = sum(counted)
    return {"percent": round(100 * len(matched) / total, 1) if total else 0.0, "matched_words": len(matched),
            "words": total, "sentences": report,
            "message": None if matched else "No match found in your library"}
