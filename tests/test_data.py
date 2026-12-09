from collections import Counter

from lora_qlora import NO_ANSWER
from lora_qlora.data import build_splits, split_pools


def _rec(title, ctx, q, answers):
    return {"title": title, "context": ctx, "question": q, "answers": {"text": answers}}


def _synthetic(n_titles=30, per_title=20, prefix="t"):
    recs = []
    for t in range(n_titles):
        for i in range(per_title):
            ctx = f"Paragraph {t}-{i} mentions token{t}_{i} and more words."
            if i % 4 == 0:
                recs.append(_rec(f"{prefix}{t}", ctx, f"unanswerable {t}-{i}?", []))
            else:
                recs.append(_rec(f"{prefix}{t}", ctx, f"What is in {t}-{i}?", [f"token{t}_{i}"]))
    return recs


def test_split_pools_filters_long_answers():
    a, u = split_pools([_rec("x", "c", "q", ["one two three four five six seven eight nine"]),
                        _rec("x", "c", "q", ["short"]), _rec("x", "c", "q", [])])
    assert len(a) == 1 and len(u) == 1 and u[0].answer == NO_ANSWER


def test_build_splits_sizes_and_wrong_context_property():
    train = _synthetic(60, 25, "tr")
    val = _synthetic(40, 25, "va")
    s = build_splits(train, val, seed=42)
    assert Counter(r.kind for r in s["train"]) == {"answerable": 700, "no answer": 300}
    assert Counter(r.kind for r in s["eval"]) == {"answerable": 50, "no answer": 50}
    assert len(s["val"]) == 50
    for r in s["train"] + s["eval"]:
        if r.kind == "no answer":
            assert r.answers == [NO_ANSWER]


def test_build_splits_is_deterministic():
    train, val = _synthetic(60, 25, "tr"), _synthetic(40, 25, "va")
    a = build_splits(train, val, seed=7)["eval"]
    b = build_splits(train, val, seed=7)["eval"]
    assert [(r.question, r.context) for r in a] == [(r.question, r.context) for r in b]
