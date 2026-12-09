"""SQuAD-style scoring: exact match, token F1 (best over all gold answers) and abstention detection."""
from __future__ import annotations

import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)

# Phrases that count as a refusal. Matching is case-insensitive.
_ABSTAIN = re.compile(
    r"not in (the )?context|no answer|not answerable|cannot be answered|can't be answered|"
    r"(does not|doesn't) (contain|provide|mention|specify|state|say|answer)|"
    r"not (mentioned|provided|specified|stated|given|found) in|insufficient information|no information",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    """Lower-case, replace punctuation with spaces, drop articles, collapse whitespace."""
    s = "".join(" " if ch in _PUNCT else ch for ch in str(text).lower())
    return " ".join(_ARTICLES.sub(" ", s).split())


def exact_match(pred: str, golds: list[str]) -> float:
    return 100.0 * max(float(normalize(pred) == normalize(g)) for g in golds)


def _f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def f1_score(pred: str, golds: list[str]) -> float:
    return 100.0 * max(_f1(pred, g) for g in golds)


def is_abstain(text: str) -> bool:
    return bool(_ABSTAIN.search(text))


def first_line(text: str) -> str:
    """The scored answer: first line of the reply, without quotes/bold and a leading 'Answer:'."""
    line = text.strip().split("\n")[0].strip().strip('"*')
    return re.sub(r"^answer:\s*", "", line, flags=re.IGNORECASE).strip()
