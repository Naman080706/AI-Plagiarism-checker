"""Build one table of human and AI texts: text, label (1 = AI), model, domain, attack, writer, split.

python -m detector.data data/detector.parquet
"""
import sys
import zlib

import pandas as pd
from huggingface_hub import hf_hub_download

from detector.model import MIN_WORDS, normalize

RAID = ("liamdugan/raid", "train.csv", "865cac74188466cb0c3b7574a10204007b57a459")
PERSUADE = ("nlpatunt/D_persuade_2", "train.csv", "e46574c188a80d631a57d9a1bc56ff0d74a3fde1")
AI_ESSAYS = ("dropslop/ai-tells-student-essays", "ai_essays.csv", "4b6a3e7f233324678a579bbb8444feb5007bd4ee")
ELLIPSE = ("https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/"
           "710963bbf1acf23a28e40643d9f937d06f047dd4/ELLIPSE_Final_github_train.csv")

UNSEEN_MODELS = ["cohere", "cohere-chat"]  # a whole model family, so no sibling is left in training
UNSEEN_DOMAIN = "reviews"
THRESHOLD_DOMAIN = "reddit"  # never trained on: thresholds must also hold for a new kind of writing
ESSAYS = "student essays"
MAX_REPEAT = 4  # most times one AI text may repeat when AI texts are the scarce class

COLUMNS = ["text", "label", "model", "domain", "attack", "writer", "split"]


def hub(repo, name, revision):
    return hf_hub_download(repo, name, repo_type="dataset", revision=revision)


def load_raid(path, chunksize=200_000):
    """RAID marks human rows with model == "human" (checked on the real rows; the dataset card does not say)."""
    kept = []
    cols = ["id", "source_id", "model", "attack", "domain", "generation"]
    for c in pd.read_csv(path, usecols=cols, chunksize=chunksize):
        human, clean = c.model.eq("human"), c.attack.eq("none")
        rate = pd.Series(0.01, c.index).mask(clean, 0.06).mask(human, 1 / 11).mask(human & clean, 1.0)
        draw = pd.util.hash_pandas_object(c.id, index=False) / 2**64
        kept.append(c[(draw < rate) & c.generation.notna()])
    r = pd.concat(kept, ignore_index=True)
    fold = r.source_id.map(lambda s: zlib.crc32(s.encode()) % 10)
    r["split"] = fold.map({0: "test", 1: "val"}).fillna("train").mask(r.domain == UNSEEN_DOMAIN, "test")
    r["split"] = r.split.mask(r.domain == THRESHOLD_DOMAIN, "val")
    r = r[~(r.model.isin(UNSEEN_MODELS) & (r.split != "test"))]
    return r.assign(text=r.generation, label=(r.model != "human").astype(int), writer="")[COLUMNS]


def load_essays(persuade, ellipse, ai):
    """Student essays, split by assignment so test topics are new. The AI essays answer the PERSUADE assignments."""
    e = pd.concat([
        pd.DataFrame({"text": ellipse.full_text, "prompt": ellipse.prompt, "model": "human", "writer": "non-native"}),
        pd.DataFrame({"text": persuade.full_text, "prompt": persuade.prompt_name, "model": "human",
                      "writer": persuade.ell_status.eq("Yes").map({True: "non-native", False: "student"})}),
        pd.DataFrame({"text": ai.text, "prompt": ai.prompt_name, "model": ai.model, "writer": ""}),
    ], ignore_index=True)
    # Some ELLIPSE essays are also in PERSUADE.
    e = e[~e.text.str.lower().str.replace(r"[^a-z0-9]", "", regex=True).str[:200].duplicated()]
    with_ai = set(ai.prompt_name)
    prompts = sorted(e.prompt.unique(), key=lambda p: (p not in with_ai, p))
    split = {p: {0: "test", 1: "val"}.get(i % 5, "train") for i, p in enumerate(prompts)}
    return e.assign(split=e.prompt.map(split), label=(e.model != "human").astype(int),
                    domain=ESSAYS, attack="none")[COLUMNS]


def clean(df):
    df = df.assign(text=df.text.map(normalize))
    return df[df.text.str.split().str.len() >= MIN_WORDS].reset_index(drop=True)


def balance(train, seed=0):
    """Equal human and AI rows in every (domain, attack), so neither topic nor attack gives the label away."""
    out = []
    for _, g in train.groupby(["domain", "attack"]):
        human, ai = g[g.label == 0], g[g.label == 1]
        n = min(len(human), MAX_REPEAT * len(ai))
        out += [human.sample(n, random_state=seed), ai.sample(n, replace=len(ai) < n, random_state=seed)]
    return pd.concat(out).sample(frac=1, random_state=seed)


def load_essay_files():
    return load_essays(pd.read_csv(hub(*PERSUADE)), pd.read_csv(ELLIPSE), pd.read_csv(hub(*AI_ESSAYS)))


def load():
    return pd.concat([load_raid(hub(*RAID)), load_essay_files()])


if __name__ == "__main__":
    df = clean(load())
    df.to_parquet(sys.argv[1])
    print(df.groupby(["split", "domain", "label"]).size().unstack(fill_value=0).to_string())
