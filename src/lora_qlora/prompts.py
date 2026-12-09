"""Prompt templates. The same QA prompt is used for training, evaluation and RAG."""
from __future__ import annotations

from . import NO_ANSWER

QA_INSTRUCTION = (
    "Use only the context to answer the question.\n"
    "Copy the shortest exact span from the context as your answer. "
    f"If the context does not contain the answer, reply {NO_ANSWER}. Give no explanation."
)


def qa_prompt(context: str, question: str) -> str:
    """Instruction + passage + question. Gold answers are never part of the prompt."""
    return f"{QA_INSTRUCTION}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


def closed_book_prompt(question: str) -> str:
    """Same instruction with an empty-context placeholder (no retrieval)."""
    return qa_prompt("[No retrieved context]", question)


def rag_prompt(passages: list[str], question: str) -> str:
    """Number the retrieved passages [1], [2], ... separated by blank lines."""
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return qa_prompt(context, question)


def chat_prompt_ids(tokenizer, text: str) -> list[int]:
    """Render one user turn with the model's chat template (plus the assistant header) and tokenize it."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]
