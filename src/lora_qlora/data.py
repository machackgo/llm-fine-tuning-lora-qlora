"""Build the SQuAD v2.0 subsets used for training and evaluation.

The task has two parts:
  * answerable rows  -> the target is a short span copied from the passage
  * no-answer rows   -> the target is the fixed string NOT IN CONTEXT

No-answer rows come from two sources: questions that SQuAD v2.0 marks as unanswerable, and
"wrong-context" rows, where an answerable question is paired with a different paragraph that
does not contain any of its gold answers (preferably from the same article, so it is on-topic).

Split sizes follow the experiment described in the README:
  train 700 answerable + 200 unanswerable + 100 wrong-context  (1,000 rows)
  val    25 answerable +  12 unanswerable +  13 wrong-context  (   50 rows, loss only)
  eval   50 answerable +  25 unanswerable +  25 wrong-context  (  100 rows)
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

from . import NO_ANSWER

MAX_ANSWER_WORDS = 8


@dataclass
class QARow:
    kind: str            # "answerable" or "no answer"
    title: str
    context: str
    question: str
    answer: str          # training target (first gold answer or NO_ANSWER)
    answers: list[str] = field(default_factory=list)  # every accepted gold answer (scoring)


def split_pools(records: Iterable[dict]) -> tuple[list[QARow], list[QARow]]:
    """Split raw SQuAD v2.0 records into short-answer answerable rows and unanswerable rows."""
    answerable, unanswerable = [], []
    for r in records:
        ctx, q = r["context"].strip(), r["question"].strip()
        golds = [t.strip() for t in r["answers"]["text"] if t.strip()]
        if not golds:
            unanswerable.append(QARow("no answer", r["title"], ctx, q, NO_ANSWER, [NO_ANSWER]))
        elif len(golds[0].split()) <= MAX_ANSWER_WORDS:
            answerable.append(QARow("answerable", r["title"], ctx, q, golds[0], golds))
    return answerable, unanswerable


def make_wrong_context(src: QARow, same_title: list[QARow], pool: list[QARow], rng: random.Random) -> QARow | None:
    """Pair src's question with another paragraph that contains none of its gold answers."""
    def ok(other: QARow) -> bool:
        low = other.context.lower()
        return other.context != src.context and not any(a.lower() in low for a in src.answers)

    candidates = [p for p in same_title if ok(p)]
    if not candidates:
        candidates = [p for p in rng.sample(pool, min(40, len(pool))) if p.title != src.title and ok(p)]
    if not candidates:
        return None
    other = rng.choice(candidates)
    return QARow("no answer", other.title, other.context, src.question, NO_ANSWER, [NO_ANSWER])


def _wrong_rows(sources, by_title, pool, n, rng):
    # Build a candidate for every source first, then keep the first n. Building all of them
    # (rather than stopping at n) keeps the random-number stream, and so the splits, stable.
    built = [make_wrong_context(s, by_title.get(s.title, []), pool, rng) for s in sources]
    return [w for w in built if w is not None][:n]


def build_splits(train_records, val_records, seed: int = 42) -> dict[str, list[QARow]]:
    """Return {"train", "val", "eval"} lists of QARow. Deterministic for a fixed seed."""
    rng = random.Random(seed)
    tr_a, tr_u = split_pools(train_records)
    va_a, va_u = split_pools(val_records)
    for pool in (tr_a, tr_u, va_a, va_u):
        rng.shuffle(pool)
    tr_by_title, va_by_title = defaultdict(list), defaultdict(list)
    for p in tr_a:
        tr_by_title[p.title].append(p)
    for p in va_a:
        va_by_title[p.title].append(p)

    train = tr_a[:700] + tr_u[:200] + _wrong_rows(tr_a[700:900], tr_by_title, tr_a, 100, rng)
    rng.shuffle(train)
    val = va_a[:25] + va_u[:12] + _wrong_rows(va_a[25:75], va_by_title, va_a, 13, rng)
    rng.shuffle(val)
    evaluation = va_a[100:150] + va_u[50:75] + _wrong_rows(va_a[200:300], va_by_title, va_a, 25, rng)
    return {"train": train, "val": val, "eval": evaluation}


def load_squad_v2_splits(seed: int = 42) -> dict[str, list[QARow]]:
    """Download SQuAD v2.0 from the Hugging Face Hub and build the splits."""
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad_v2")
    return build_splits(ds["train"], ds["validation"], seed=seed)
