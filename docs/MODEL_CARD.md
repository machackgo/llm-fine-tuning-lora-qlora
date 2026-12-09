---
base_model: google/gemma-3-1b-it
library_name: peft
pipeline_tag: text-generation
license: gemma
language:
- en
datasets:
- rajpurkar/squad_v2
tags:
- lora
- peft
- extractive-qa
- squad_v2
- abstention
- base_model:adapter:google/gemma-3-1b-it
---

# Gemma-3-1B-it · LoRA r=8 · Extractive QA with abstention (SQuAD v2.0)

A LoRA adapter for [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it). Given a passage and a
question, it replies with the **shortest answer span copied from the passage**. If the passage does not contain
the answer, it replies **`NOT IN CONTEXT`**.

Trained as part of WPI CS 554 (NLP), Fall 2026. Code, full results and analysis:
[github.com/machackgo/llm-fine-tuning-lora-qlora](https://github.com/machackgo/llm-fine-tuning-lora-qlora)

This repository contains **only the adapter** (about 25 MB). You need access to the gated base model.

## Results (100 held-out SQuAD v2.0 validation rows, greedy decoding)

| System | Exact Match (50 answerable) | F1 (50 answerable) | Abstain % (50 no-answer) |
|---|---:|---:|---:|
| Base gemma-3-1b-it | 64.0 | 79.4 | 24.0 |
| **This adapter** | **74.0** | **80.1** | **74.0** |

Measured on an NVIDIA T4 in Colab (bf16 weights). The run was repeated in full three times with identical metrics.

**CPU re-evaluation (Dec 2026, independent check of this exact file)**: fp32 on CPU, same 100 rows and prompt.
Base EM 62.0 / F1 79.1 / abstain 24.0; adapter **EM 74.0 / F1 81.1 / abstain 72.0**. The small differences
(1–2 rows) come from fp32 vs bf16 arithmetic changing a few greedy outputs.

## Training

| Setting | Value |
|---|---|
| Base model | google/gemma-3-1b-it (bf16, eager attention) |
| Method | LoRA (PEFT 0.20.0) |
| Rank / alpha / dropout | 8 / 16 / 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Trainable parameters | 6,522,880 (0.65 % of 1.0 B) |
| Data | 996 SQuAD v2.0 train rows (≤512 tokens): 700 answerable with answers of ≤8 words, 200 unanswerable, 100 "wrong-context" (question paired with a paragraph that lacks its answer) |
| Loss | answer tokens + `<end_of_turn>` only (prompt masked with -100) |
| Epochs / LR / batch | 3 / 2e-4 / 2 × 16 gradient accumulation (effective 32) |
| Precision | fp16 mixed precision (T4) |
| Hardware / time | 1 × NVIDIA T4 16 GB, 9.9 min, peak 9.76 GB |
| Train loss | 2.915 → 0.203 |

## How to use

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_id = "google/gemma-3-1b-it"
tok = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id, dtype="auto", device_map="auto", attn_implementation="eager")
model = PeftModel.from_pretrained(model, "MOHDMUBASHIR/gemma-3-1b-it-squad2-lora-r8")

prompt = (
    "Use only the context to answer the question.\n"
    "Copy the shortest exact span from the context as your answer. "
    "If the context does not contain the answer, reply NOT IN CONTEXT. Give no explanation.\n\n"
    "Context:\nThe University of Kansas School of Business is a public business school ...\n\n"
    "Question: What kind of institution is KU's School of Business?\nAnswer:"
)
inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                 return_dict=True, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

The training prompt used the same structure: an instruction to answer only from the context with the shortest span
or `NOT IN CONTEXT`, then `Context:`, `Question:` and `Answer:`. Its exact wording came from the course materials.
The wording above is a close paraphrase. **The adapter is sensitive to this wording.** With the paraphrased
prompt (the GitHub repository's `scripts/evaluate.py`, run on a Mac), the same 100 rows gave EM 70.0 / F1 79.4 /
abstain 68.0. With the original training prompt the results were EM 74.0 / F1 81.1 / abstain 72.0 (CPU) and
74.0 / 80.1 / 74.0 (T4).

## Intended use and limitations

- **Intended use:** a teaching and portfolio example of parameter-efficient fine-tuning for grounded, extractive QA. It is not a production QA system.
- **Over-refusal:** it refused 3 answerable questions that the base model answered. With retrieved passages, it sometimes refuses even when a non-gold passage contains the answer.
- **Span length:** the preference for short spans can cut answers too short. Example: "designs" instead of "designs into reality".
- **Small evaluation:** 100 rows; one row is worth 2 EM points.
- **English, Wikipedia-style passages only.** It has not been evaluated on other domains or languages.
- It does not add factual knowledge. Without a passage it mostly refuses or guesses.

## AI assistance
The portfolio code and this card were prepared with the help of Claude Code (Anthropic). The adapter and all results come from the original course run.

## License

This adapter is a Model Derivative of Gemma. Use is subject to the
[Gemma Terms of Use](https://ai.google.dev/gemma/terms) and the
[Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
Training data: SQuAD v2.0 (CC BY-SA 4.0).

## Citation

```bibtex
@misc{faraz2026gemmalora,
  author = {Mohammed Mubashir Uddin Faraz},
  title  = {Gemma-3-1B-it LoRA r=8 for extractive QA with abstention},
  year   = {2026},
  howpublished = {\url{https://github.com/machackgo/llm-fine-tuning-lora-qlora}}
}
```
