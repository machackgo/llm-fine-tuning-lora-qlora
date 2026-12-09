"""Evaluate a model on the 100-row SQuAD v2.0 eval split.

EM and F1 use the 50 answerable rows only; abstain % uses the 50 no-answer rows only.
"""
from __future__ import annotations

import statistics as st

from .generation import chat_generate
from .metrics import exact_match, f1_score, first_line, is_abstain
from .prompts import qa_prompt


def score_records(rows, replies) -> tuple[dict, list[dict]]:
    recs = []
    for row, raw in zip(rows, replies):
        ans = first_line(raw)
        recs.append({"kind": row.kind, "question": row.question, "gold": row.answers, "raw": raw,
                     "answer": ans, "abstain": is_abstain(raw),
                     "em": exact_match(ans, row.answers), "f1": f1_score(ans, row.answers)})
    answerable = [r for r in recs if r["kind"] == "answerable"]
    no_answer = [r for r in recs if r["kind"] == "no answer"]
    summary = {
        "EM": round(st.mean(r["em"] for r in answerable), 1) if answerable else None,
        "F1": round(st.mean(r["f1"] for r in answerable), 1) if answerable else None,
        "abstain %": round(100 * st.mean(r["abstain"] for r in no_answer), 1) if no_answer else None,
        "n_answerable": len(answerable), "n_no_answer": len(no_answer),
    }
    return summary, recs


def evaluate(model, tokenizer, rows, batch_size: int = 16) -> tuple[dict, list[dict]]:
    replies = chat_generate(model, tokenizer, [qa_prompt(r.context, r.question) for r in rows],
                            batch_size=batch_size, max_new_tokens=32)
    return score_records(rows, replies)
