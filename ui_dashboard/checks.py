"""Lead-1, Arabic ROUGE and output checks.

The rules are copied from notebook 08 so that the dashboard reports the same
numbers as the final evaluation.
"""
import re
import unicodedata
from collections import Counter

from rouge_score import rouge_scorer

LEAD_SPLIT = re.compile(r"(?<=[.!؟])\s+")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
MARKERS = re.compile(r"<\|[^>]+\|>|</?s>|^(?:assistant|user|system)\s*:", re.IGNORECASE)
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def lead_1(article):
    """First sentence of the article (the Lead-1 baseline in notebook 08)."""
    return LEAD_SPLIT.split(article.strip(), maxsplit=1)[0]


# ------------------------------------------------------------------ ROUGE
def tokenize(text):
    text = re.sub("[إأآ]", "ا", text.lower()).replace("ى", "ي")
    text = re.sub(r"[ـ\u064B-\u065F\u0670]", "", text)
    return re.findall(r"\w+", text)


class _ArabicTokenizer:
    tokenize = staticmethod(tokenize)


_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=_ArabicTokenizer())


def rouge(reference, summary):
    """ROUGE-1/2/L F1 x 100."""
    scores = _scorer.score(reference, summary)
    return {name.upper().replace("ROUGE", "ROUGE-"): round(100 * s.fmeasure, 2)
            for name, s in scores.items()}


# ------------------------------------------------------------------ checks
def _words(text):
    text = re.sub("[إأآ]", "ا", text.lower())
    return text.replace("ى", "ي").replace("ـ", "").split()


def _numbers(text):
    return set(re.findall("[0-9]+", text.translate(DIGITS)))


def _sentences(summary):
    parts = re.split(r"[.!?؟…]+(?=\s|$)", summary)
    return sum(bool(re.search(r"\w", part)) for part in parts)


def _arabic_share(summary):
    letters = [c for c in summary if c.isalpha()]
    if not letters:
        return None
    return sum("ARABIC" in unicodedata.name(c, "") for c in letters) / len(letters)


def quality_checks(article, summary):
    """The automatic checks from notebook 08 for one summary. True means flagged."""
    text = summary.strip()
    tokens = _words(text)
    share = _arabic_share(text)
    common = Counter(tokens) & Counter(_words(article))
    phrases = list(zip(tokens, tokens[1:], tokens[2:]))
    missing = sorted(_numbers(text) - _numbers(article))
    return {
        "words": len(text.split()),
        "sentences": _sentences(text),
        "empty": not text,
        "not one or two sentences": _sentences(text) not in (1, 2),
        "less than half Arabic letters": share is not None and share < 0.5,
        "mixed Han characters": bool(share) and bool(HAN.search(text)),
        "chat markers / no letters": bool(text) and (share is None or bool(MARKERS.search(text))),
        "repeated three-word phrase": len(tokens) >= 6 and len(phrases) > len(set(phrases)),
        "high overlap with article (>=90%)": len(tokens) >= 8 and sum(common.values()) >= 0.9 * len(tokens),
        "number not in article": bool(missing),
        "missing numbers": ", ".join(missing),
    }
