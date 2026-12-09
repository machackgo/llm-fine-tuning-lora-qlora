"""Label masking with a tiny fake tokenizer (no model download needed)."""
from lora_qlora.features import IGNORE_INDEX, collate, encode_example

BOS, EOT, PAD = 2, 106, 0


class FakeTokenizer:
    """Whitespace tokenizer with a Gemma-like chat template."""

    def __init__(self):
        self.vocab = {}

    def _id(self, w):
        return self.vocab.setdefault(w, 1000 + len(self.vocab))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = "<bos> <start_of_turn> user " + messages[0]["content"] + " <end_of_turn> <start_of_turn> model"
        return text

    def __call__(self, text, add_special_tokens=False):
        ids = []
        for w in text.split():
            ids.append(BOS if w == "<bos>" else EOT if w == "<end_of_turn>" else self._id(w))
        return {"input_ids": ids}


def test_only_answer_and_end_of_turn_are_supervised():
    tok = FakeTokenizer()
    f = encode_example(tok, "KU is a public school .", "What kind ?", "public", EOT)
    assert len(f["input_ids"]) == len(f["labels"]) == len(f["attention_mask"])
    assert f["input_ids"].count(BOS) == 1
    supervised = [t for t in f["labels"] if t != IGNORE_INDEX]
    assert supervised == [tok.vocab["public"], EOT]
    assert f["labels"][-1] == EOT and f["labels"][0] == IGNORE_INDEX
    # labels are aligned with input_ids (the model shifts them internally)
    n = len(supervised)
    assert f["input_ids"][-n:] == supervised


def test_no_answer_target():
    tok = FakeTokenizer()
    f = encode_example(tok, "ctx", "q ?", "NOT IN CONTEXT", EOT)
    assert len([t for t in f["labels"] if t != IGNORE_INDEX]) == 4  # NOT IN CONTEXT + EOT


def test_collate_pads_labels_with_ignore_index():
    batch = [{"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3]},
             {"input_ids": [1], "attention_mask": [1], "labels": [1]}]
    out = collate(batch, PAD)
    assert out["input_ids"].tolist() == [[1, 2, 3], [1, PAD, PAD]]
    assert out["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert out["labels"].tolist() == [[-100, 2, 3], [1, -100, -100]]
