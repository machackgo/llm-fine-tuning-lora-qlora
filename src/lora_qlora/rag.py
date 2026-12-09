"""BM25 retrieval over a paragraph library, Recall@k, and retrieval-augmented prompts.

Library file format (JSON):
  {"corpus": ["paragraph 0", "paragraph 1", ...],
   "questions": [{"question": "...", "answers": ["..."], "gold_doc": 123}, ...]}
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .prompts import closed_book_prompt, rag_prompt

_TOKEN = re.compile(r"\b\w+\b")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    def __init__(self, corpus: list[str]):
        from rank_bm25 import BM25Okapi

        self.corpus = corpus
        self.index = BM25Okapi([tokenize(doc) for doc in corpus])

    def retrieve(self, question: str, k: int = 5) -> list[int]:
        """Ids of the k highest-scoring paragraphs, best first."""
        import numpy as np

        scores = self.index.get_scores(tokenize(question))
        return [int(i) for i in np.argsort(scores)[::-1][:k]]


def recall_at_k(questions: list[dict], k: int) -> float:
    """Percent of questions whose gold paragraph id is among the first k retrieved ids."""
    hits = [q["gold_doc"] in q["retrieved"][:k] for q in questions]
    return 100.0 * sum(hits) / len(hits)


def make_prompt(question: dict, corpus: list[str], k: int) -> str:
    """k = 0 -> closed book; otherwise the top-k retrieved paragraphs."""
    if k == 0:
        return closed_book_prompt(question["question"])
    return rag_prompt([corpus[i] for i in question["retrieved"][:k]], question["question"])


def oracle_prompt(question: dict, corpus: list[str]) -> str:
    return rag_prompt([corpus[question["gold_doc"]]], question["question"])


def load_library(path: str | Path) -> tuple[list[str], list[dict]]:
    data = json.loads(Path(path).read_text())
    return data["corpus"], data["questions"]
