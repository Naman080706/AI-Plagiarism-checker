"""Two small local models: sentence embeddings, and entailment (does text A say what text B says?)."""
from functools import lru_cache
from math import log2

import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

EMBED = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
ENTAIL = ("cross-encoder/nli-deberta-v3-small", "fa2804872c3b4bd748f38c0185cc85775361e735")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DIM = 384


@lru_cache
def load(kind, name, revision):
    # Half precision is 3x faster on a GPU and moves scores by under 0.01. CPUs need full precision.
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    model = kind.from_pretrained(name, revision=revision, dtype=dtype, use_kernels=False).to(DEVICE).eval()
    return AutoTokenizer.from_pretrained(name, revision=revision), model


def batches(tokenizer, columns, max_length, size=64):
    """Yield (row numbers, encoded batch), with similar lengths together to waste less padding."""
    order = sorted(range(len(columns[0])), key=lambda i: sum(len(c[i]) for c in columns))
    for s in range(0, len(order), size):
        ids = order[s:s + size]
        yield ids, tokenizer(*[[c[i] for i in ids] for c in columns], truncation=True, max_length=max_length,
                             padding=True, return_tensors="pt").to(DEVICE)


@torch.inference_mode()
def embed(texts, size=64):
    """One unit-length vector per text, as a numpy array. size: texts at a time; more is faster and takes more GPU memory."""
    tokenizer, model = load(AutoModel, *EMBED)
    out = torch.zeros(len(texts), DIM)
    for ids, enc in batches(tokenizer, [texts], 256, size) if texts else []:
        mask = enc["attention_mask"].unsqueeze(-1)
        mean = (model(**enc).last_hidden_state * mask).sum(1) / mask.sum(1)
        out[ids] = torch.nn.functional.normalize(mean.float(), dim=1).cpu()
    return out.numpy()


def shared_rare(a, b):
    """How many words two texts share, where rare words count more. About 0 to 9.

    The embedding model's word list runs from common to rare ("the" is number 1996), so its numbers tell how rare a word is.
    """
    a, b = load(AutoModel, *EMBED)[0]([a, b], add_special_tokens=False)["input_ids"]
    return log2(1 + sum(log2(i - 1995) for i in set(a) & set(b) if i > 1995))


@torch.inference_mode()
def judge(premises, hypotheses, model=ENTAIL):
    """For each pair, how likely the premise implies the hypothesis and how likely it contradicts it, 0 to 1."""
    tokenizer, model = load(AutoModelForSequenceClassification, *model)
    ids_of = {v.lower(): k for k, v in model.config.id2label.items()}
    columns = [ids_of["entailment"], ids_of["contradiction"]]
    out = [None] * len(premises)
    for ids, enc in batches(tokenizer, [premises, hypotheses], 512) if premises else []:
        for i, p in zip(ids, model(**enc).logits.float().softmax(-1)[:, columns].tolist()):
            out[i] = p
    return out


def entailment(premises, hypotheses):
    return [implies for implies, _ in judge(premises, hypotheses)]
