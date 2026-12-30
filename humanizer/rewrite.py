"""Rewrite a text several times, drop rewrites that change its meaning or facts, keep the most human one."""
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

from plagiarism.check import QUOTE, REFERENCES
from plagiarism.library import sentences, words
from plagiarism.models import DEVICE, embed, judge, load

WRITER = ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")
JUDGE = ("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7")
TRAINED = Path("data/models/rewriter")  # what humanizer/train.py adds to WRITER. Used when the folder exists
REWRITES = 8
MAX_WORDS = 600  # per piece: 8 longer rewrites do not fit in 6 GB of GPU memory
MIN_BODY = 8     # words. Shorter paragraphs are headings, captions and names
EVIDENCE = 3     # sentences of one text that may together support a sentence of the other
# Set on 60 rewrites of 10 other essays. Rejects 92% of rewrites with one reversed sentence, but only about half of
# those with one sentence added or dropped, so a person still has to read the result.
MIN_SUPPORT = 0.8        # average over all sentences: does it follow from the other text?
MAX_CONTRADICTION = 0.7  # worst sentence: does the other text contradict it?
# Detector points for one added slang word per 100 words. One in a 200-word text costs as much as the whole "Can't tell"
# range. On earlier training rewrites, lower values still preferred slang to win detector points.
SLANG_COST = 10
# Share of 5-word runs that also stand in the original. One of 1,600 rewrites by earlier writers was above it, but 200 of
# 800 by a writer that had learned to copy, most of those almost word for word.
MAX_COPIED = 0.5

# Kaggle's T4 has no bfloat16 of its own and is slow at imitating it.
HALF = torch.bfloat16 if DEVICE == "cpu" or torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
AT_ONCE = 5 if DEVICE == "cuda" and torch.cuda.get_device_properties(0).total_memory > 12e9 else 1  # texts that fit

PROMPT = """Rewrite the text below so it reads as if a person wrote it.

- Keep the meaning of every sentence. Add nothing, drop nothing and change no claim.
- Copy every number, name, quotation and citation exactly as it is.
- Change the wording and sentence structure throughout. Mix short and long sentences. Use plain words.
- Keep the tone of the text, as formal or informal as it is. Use standard written English: no slang, no chatty filler.
- Keep the same paragraphs and roughly the same length.
- Reply with the rewritten text only.

Text:
"""

NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*%?")
CITATION = re.compile(r"\([^()]*\b\d{4}[a-z]?\b[^()]*\)|\[\d+(?:\s*[,–-]\s*\d+)*\]|https?://[^\s)]+")
CAPITAL = re.compile(r"\b[A-Z][\w-]*")
END = re.compile(r"[.!?][\"')\]]*$")
STRAIGHT = str.maketrans("‘’“”", "''\"\"")
# shortcut: a fixed list, mostly the words the first training run learned to add; extend it if a new run finds others
SLANG = re.compile(
    r"\b(?:yeah?|yep|yup|nah|nope|ok|okay|hey|wow|boom|oops|ugh|huh|gotta|gonna|wanna|gimme|lemme|dunno|kinda|sorta|outta|"
    r"ain't|y'all|em|cuz|stuff|folks?|kids?|guys?|dudes?|bros?|buddy|buddies|cops?|bucks|cool(?:er|est)?|awesome|epic|legit|"
    r"lame|dumb|super|totally|honestly|basically|literally|crazy|insane|wild|weird|nasty|gross|goofy|mess(?:y|es|ed|ing)?|"
    r"chill(?:ed|ing)?|vibes?|hyped?|freak\w*|sucks?|screw(?:ed|ing)?|crap\w*|damn|heck|hell|pics?|info|temps?|bunch|tons?|"
    r"loads|lots|dig|ditch(?:ed|ing)?|nail(?:s|ed) it|pretty much|you know,|look,|big deal|bottom line|no-brainer|for real|"
    r"my take|hang(?:ing)? out|popp?(?:ed|ing|s)? up|the (?:thing|deal) is|"
    r"way (?:more|less|too|better|worse|easier|harder|bigger|faster))(?![\w'])", re.I)


def names(text):
    """Capitalized words inside sentences. A name that only ever starts sentences is left to the meaning check."""
    return {m.group() for a, b in sentences(text) if END.search(text[a:b])  # headings capitalize ordinary words
            for m in CAPITAL.finditer(text[a:b]) if text[a:a + m.start()].strip("\"'([ ") and m.group() != "I"}


def same_facts(original, rewrite):
    """Numbers, names, quotations and citations must be the same in both texts."""
    a, b = original.translate(STRAIGHT), rewrite.translate(STRAIGHT)
    if any(set(p.findall(a)) != set(p.findall(b)) for p in (NUMBER, QUOTE, CITATION)):
        return False
    return names(a) <= set(re.findall(r"[\w-]+", b)) and {n.lower() for n in names(b)} <= {w for w, _, _ in words(a)} | {
        w.lower() for w in re.findall(r"[\w-]+", a)}


def meaning(original, rewrites):
    """For each rewrite, (support, contradiction) of every sentence of each text by the other text, 0 to 1."""
    texts = [[t[a:b] for a, b in sentences(t)] for t in [original, *rewrites]]
    flat = embed([s for t in texts for s in t])
    vectors, at = [], 0
    for t in texts:
        vectors.append(flat[at:at + len(t)])
        at += len(t)
    premises, claims, owner = [], [], []
    for k in range(1, len(texts)):
        for source, target in ((0, k), (k, 0)):
            for i, near in enumerate(vectors[target] @ vectors[source].T):
                best = sorted(near.argsort()[-EVIDENCE:])  # in reading order
                premises.append(" ".join(texts[source][j] for j in best))
                claims.append(texts[target][i])
                owner.append(k - 1)
    _, model = load(AutoModelForSequenceClassification, *JUDGE)
    model.to(DEVICE)
    out = [[] for _ in rewrites]
    for k, p in zip(owner, judge(premises, claims, JUDGE)):
        out[k].append(p)
    if DEVICE == "cuda":  # the writing model needs this room
        model.to("cpu")
        torch.cuda.empty_cache()
    return out


def same_meaning(scores):
    support, contradiction = zip(*scores)
    return sum(support) / len(support) >= MIN_SUPPORT and max(contradiction) <= MAX_CONTRADICTION


def slang(original, rewrite):
    """Slang words per 100 words of the rewrite that the original does not have."""
    a, b = (Counter(w.lower() for w in SLANG.findall(t.translate(STRAIGHT))) for t in (original, rewrite))
    return 100 * (b - a).total() / max(1, len(rewrite.split()))


def copied(original, rewrite):
    """Share of the rewrite's 5-word runs that the original has too, outside quotations, which must stay the same."""
    a, b = ([w for w, _, _ in words(QUOTE.sub(" ", t.translate(STRAIGHT)))] for t in (original, rewrite))
    a, b = ([tuple(t[i:i + 5]) for i in range(len(t) - 4)] for t in (a, b))
    known = set(a)
    return sum(run in known for run in b) / max(1, len(b))


def load_writer(device=DEVICE):
    name, revision = WRITER
    small = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=HALF)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=HALF, device_map={"": device},
                                                 quantization_config=small if DEVICE == "cuda" else None,
                                                 use_kernels=False)
    return AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left"), model


@lru_cache
def writer(trained=TRAINED):
    tokenizer, model = load_writer()
    if trained and (trained / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, trained)
        for name, weight in model.named_parameters():
            if "lora_" in name:  # saved in 32 bits, which doubles the memory that writing needs
                weight.data = weight.data.to(HALF)
    return tokenizer, model.eval()


def write(text, n=REWRITES):
    return write_batch([text], n)[0]


@torch.inference_mode()
def write_batch(texts, n=REWRITES, trained=TRAINED):
    """n rewrites of each text. Writing several texts at once is faster but needs more GPU memory."""
    tokenizer, model = writer(trained)
    enc = tokenizer.apply_chat_template([[{"role": "user", "content": PROMPT + t}] for t in texts], padding=True,
                                        add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    size = enc["input_ids"].shape[1]
    try:
        out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=0.9, top_k=0, num_return_sequences=n,
                             max_new_tokens=int(size * 1.3))
    except torch.OutOfMemoryError:
        if len(texts) == 1:
            raise
        out = None
    if out is None:  # outside the except block, which keeps the memory of the failed try alive
        torch.cuda.empty_cache()
        half = len(texts) // 2
        return write_batch(texts[:half], n, trained) + write_batch(texts[half:], n, trained)
    new = [t.strip() for t in tokenizer.batch_decode(out[:, size:], skip_special_tokens=True)]
    return [new[i:i + n] for i in range(0, len(new), n)]


def passing(original, rewrites):
    """The different rewrites that keep the facts and the meaning."""
    fine = [r for r in dict.fromkeys(rewrites) if r and same_facts(original, r)]
    return [r for r, s in zip(fine, meaning(original, fine)) if same_meaning(s)] if fine else []


def choose(original, rewrites, detector):
    """The passing rewrite the detector finds most human without added slang, or None. Also returns how many passed."""
    passed = passing(original, rewrites)
    if not passed:
        return None, 0
    scores = [sum(p) / len(p) + SLANG_COST * slang(original, r) for r, p in zip(passed, detector.scores(passed))]
    return passed[scores.index(min(scores))], len(passed)


def pieces(paragraphs):
    """Group paragraphs into pieces of similar size, at most MAX_WORDS each: lists of (paragraph number, text)."""
    units = []
    for i, p in enumerate(paragraphs):
        part = []
        for sentence in [p[a:b] for a, b in sentences(p)] if len(p.split()) > MAX_WORDS else [p]:
            if part and len(" ".join([*part, sentence]).split()) > MAX_WORDS / 2:
                units.append((i, " ".join(part)))
                part = []
            part.append(sentence)
        units.append((i, " ".join(part)))
    total = sum(len(u.split()) for _, u in units)
    goal = total / math.ceil(total / MAX_WORDS)
    out, size = [[]], 0
    for i, u in units:
        n = len(u.split())
        if out[-1] and (size >= goal or size + n > MAX_WORDS):
            out.append([])
            size = 0
        out[-1].append((i, u))
        size += n
    return out


def stays(text):
    """Headings, captions, single names and sentences too long to rewrite in one go."""
    return not MIN_BODY <= len(text.split()) <= MAX_WORDS or not END.search(text)


def restore(texts, fixed, rewrite):
    """The rewrite with fixed paragraphs put back, or None when its paragraphs do not line up or are mostly copied."""
    new = [line.strip() for line in rewrite.split("\n") if line.strip()]
    if len(new) != len(texts):
        return None
    before, after = ("\n".join(p for p, f in zip(t, fixed) if not f) for t in (texts, new))
    return None if copied(before, after) > MAX_COPIED else [t if f else n for t, f, n in zip(texts, fixed, new)]


def humanize(paragraphs, detector, locked=(), rewrites=None):
    """Rewrite piece by piece. Yields (pieces done, pieces, pieces changed, paragraphs so far) before the first and after each one.

    Headings, short lines, the reference list and `locked` paragraph numbers stay as they are. `rewrites` replaces
    `write`, to measure rewrites made earlier.
    """
    paragraphs = [" ".join(p.split()) for p in paragraphs]
    end = next((i for i, p in enumerate(paragraphs) if REFERENCES.match(p)), len(paragraphs))
    todo, out, changed = pieces(paragraphs), [[] for _ in paragraphs], 0
    yield 0, len(todo), 0, paragraphs
    for done, piece in enumerate(todo, 1):
        texts = [t for _, t in piece]
        fixed = [i >= end or i in locked or stays(t) for i, t in piece]
        if not all(fixed):
            options = [restore(texts, fixed, r) for r in (rewrites or write)("\n\n".join(texts))]
            best, _ = choose("\n\n".join(texts), ["\n\n".join(o) for o in options if o], detector)
            if best:
                texts = best.split("\n\n")
                changed += 1
        for (i, _), t in zip(piece, texts):
            out[i].append(t)
        yield done, len(todo), changed, [" ".join(o) for o in out]
