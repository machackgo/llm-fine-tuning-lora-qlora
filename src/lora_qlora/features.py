"""Turn a QA row into a causal-LM training example with answer-only supervision.

input_ids = chat-formatted prompt + answer tokens + end-of-turn token
labels    = -100 on every prompt position (ignored by the loss), answer + end-of-turn elsewhere

The model shifts labels internally, so labels are aligned with input_ids here.
"""
from __future__ import annotations

from .prompts import chat_prompt_ids, qa_prompt

IGNORE_INDEX = -100


def encode_example(tokenizer, context: str, question: str, answer: str, end_of_turn_id: int) -> dict:
    prompt_ids = chat_prompt_ids(tokenizer, qa_prompt(context, question))
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + answer_ids + [end_of_turn_id]
    labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids + [end_of_turn_id]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def build_features(tokenizer, rows, end_of_turn_id: int, max_len: int = 512) -> list[dict]:
    """Encode rows and drop any example longer than max_len tokens."""
    feats = [encode_example(tokenizer, r.context, r.question, r.answer, end_of_turn_id) for r in rows]
    return [f for f in feats if len(f["input_ids"]) <= max_len]


def collate(batch, pad_token_id: int) -> dict:
    """Right-pad a batch: ids with pad_token_id, attention with 0, labels with -100."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    def pad(key, value):
        return pad_sequence([torch.tensor(x[key]) for x in batch], batch_first=True, padding_value=value)

    return {"input_ids": pad("input_ids", pad_token_id), "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", IGNORE_INDEX)}
