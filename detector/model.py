"""Text clean-up, windows and scoring. Training, evaluation and the app all use these."""
import re
import unicodedata

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MIN_WORDS = 100
WINDOW_WORDS = 350  # about 512 tokens
MAX_TOKENS = 512

# The student corpora had curly quotes, dashes and Markdown stripped, so the model must never see them:
# it would learn "curly quote = AI" instead of learning about the writing.
FOLD = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "*": None, "#": None,
    # Cyrillic and Greek letters that look Latin, swapped in to fool detectors. Fine to undo: English only.
    **dict(zip("\u0430\u0435\u043e\u0456\u0441\u0440\u0443\u0445\u0455\u0458", "aeoicpyxsj")),
    **dict(zip("\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425\u0406\u0405\u0408", "ABEKMHOPCTXISJ")),
    **dict(zip("\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a5\u03a7", "ABEZHIKMNOPTYX")),
    "\u200b": None, "\u200c": None, "\u200d": None, "\u2060": None, "\ufeff": None, "\u00ad": None,
})


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).translate(FOLD)).strip()


def windows(text):
    """(start, end) character offsets of each part. The last part overlaps the one before, so none is tiny."""
    words = [m.span() for m in re.finditer(r"\S+", text)]
    parts = []
    for i in range(0, len(words), WINDOW_WORDS):
        i = max(min(i, len(words) - WINDOW_WORDS), 0)  # slide a short last part back to full size
        chunk = words[i:i + WINDOW_WORDS]
        parts.append((chunk[0][0], chunk[-1][1]))
    return parts


def label(score, t_ai, t_human):
    if score >= t_ai:
        return "Likely AI"
    return "Likely human" if score <= t_human else "Can't tell"


class Detector:
    def __init__(self, path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        # use_kernels=False, here and in every other load: otherwise transformers downloads extra code and runs it.
        self.model = AutoModelForSequenceClassification.from_pretrained(path, use_kernels=False).float().to(self.device).eval()

    @torch.inference_mode()
    def scores(self, texts, batch=32):
        """One list of part scores per text. Higher means more AI-like; a text's score is the mean of its parts."""
        parts = [(i, normalize(t[a:b])) for i, t in enumerate(texts) for a, b in windows(t)]
        order = sorted(range(len(parts)), key=lambda k: len(parts[k][1]))  # similar lengths together: less padding
        flat = [0.0] * len(parts)
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            enc = self.tokenizer([parts[k][1] for k in ids], truncation=True, max_length=MAX_TOKENS,
                                 padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits
            for k, v in zip(ids, (logits[:, 1] - logits[:, 0]).tolist()):
                flat[k] = v
        out = [[] for _ in texts]
        for (i, _), v in zip(parts, flat):
            out[i].append(v)
        return out
