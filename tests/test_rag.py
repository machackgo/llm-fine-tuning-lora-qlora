from lora_qlora.prompts import closed_book_prompt
from lora_qlora.rag import BM25Retriever, make_prompt, recall_at_k, tokenize

CORPUS = [
    "Formic acid is found in the secretions of stinging ants.",
    "Acetic acid is found in vinegar.",
    "Microlensing makes a star appear to brighten when light is focused.",
    "Dicots have a tap root system while monocots have fibrous roots.",
]


def test_tokenize():
    assert tokenize("Formic acid, HCO2H!") == ["formic", "acid", "hco2h"]


def test_retrieve_ranks_relevant_paragraph_first():
    r = BM25Retriever(CORPUS)
    assert r.retrieve("Where is formic acid found?", k=2)[0] == 0
    assert r.retrieve("which plants have a tap root system", k=1) == [3]


def test_recall_at_k():
    qs = [{"gold_doc": 0, "retrieved": [0, 1]}, {"gold_doc": 2, "retrieved": [1, 2]}]
    assert recall_at_k(qs, 1) == 50.0 and recall_at_k(qs, 2) == 100.0


def test_make_prompt_numbering_and_closed_book():
    q = {"question": "Q?", "retrieved": [1, 0], "gold_doc": 0}
    assert make_prompt(q, CORPUS, 0) == closed_book_prompt("Q?")
    p = make_prompt(q, CORPUS, 2)
    assert f"[1] {CORPUS[1]}\n\n[2] {CORPUS[0]}" in p and p.endswith("Question: Q?\nAnswer:")
