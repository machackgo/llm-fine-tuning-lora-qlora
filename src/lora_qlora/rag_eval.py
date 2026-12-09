"""Score one retrieval setting on every question (EM, F1, abstain % over all questions)."""
from __future__ import annotations

import statistics as st

from .generation import chat_generate
from .metrics import exact_match, f1_score, first_line, is_abstain


def score_setting(model, tokenizer, questions, prompts, k, batch_size: int = 16):
    """k=0 closed book, k=None oracle, else BM25 top-k. Golds are read only after generation."""
    replies = chat_generate(model, tokenizer, prompts, batch_size=batch_size, max_new_tokens=32)
    recs = []
    for q, raw in zip(questions, replies):
        ans = first_line(raw)
        hit = True if k is None else (k > 0 and q["gold_doc"] in q["retrieved"][:k])
        recs.append({"question": q["question"], "gold": q["answers"], "raw": raw, "answer": ans,
                     "em": exact_match(ans, q["answers"]), "f1": f1_score(ans, q["answers"]),
                     "abstain": is_abstain(raw), "hit": hit})
    summary = {"Recall@k": round(100 * st.mean(r["hit"] for r in recs), 1),
               "EM": round(st.mean(r["em"] for r in recs), 1),
               "F1": round(st.mean(r["f1"] for r in recs), 1),
               "abstain %": round(100 * st.mean(r["abstain"] for r in recs), 1)}
    return summary, recs
