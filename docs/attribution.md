# Attribution and authorship

This was an individual assignment in WPI CS 554 (Natural Language Processing), Fall 2026.

| Part | Who | Notes |
|---|---|---|
| Assignment design, fixed hyperparameters (r=8, 3 epochs, lr 2e-4, batch 2×16), data-split protocol, evaluation protocol, SciQ hard set | Course staff | Not redistributed. Described here only as far as needed to explain the results. |
| Course notebook scaffolding (data loading, evaluation helpers, viewers, plots) | Course staff | Not included in this repository. |
| Completed implementations in the course run: model loading and chat-template inference, prompt design, answer-only label masking, LoRA and QLoRA (NF4) setup, training loop, BM25 index and retrieval, Recall@k, RAG prompt construction, adapter loading, 2 × 2 experiment | Mohammed Mubashir Uddin Faraz | |
| Analysis and written discussion of results (basis of [findings.md](findings.md)) | Mohammed Mubashir Uddin Faraz | |
| This repository's code (`src/`, `scripts/`, `tests/`) | Mohammed Mubashir Uddin Faraz | Written for this portfolio as a standalone re-implementation of the pipeline; it does not copy the course notebook. |

## AI assistance

The portfolio re-implementation, tests and documentation were written with the help of Claude Code (Anthropic) and reviewed by the author.

## Third-party components

| Component | License / terms |
|---|---|
| [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it) | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and [Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) |
| [SQuAD v2.0](https://rajpurkar.github.io/SQuAD-explorer/) (`rajpurkar/squad_v2`) | CC BY-SA 4.0 |
| [SciQ](https://huggingface.co/datasets/allenai/sciq) (`allenai/sciq`) | CC BY-NC 3.0 |
| Transformers, PEFT, Datasets, Accelerate | Apache-2.0 |
| bitsandbytes | MIT |
| rank_bm25 | Apache-2.0 |

## References
- E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* 2021.
- T. Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs.* 2023.
- P. Rajpurkar, R. Jia, P. Liang. *Know What You Don't Know: Unanswerable Questions for SQuAD.* 2018.
- J. Welbl, N. F. Liu, M. Gardner. *Crowdsourcing Multiple Choice Science Questions* (SciQ). 2017.
- S. Robertson, H. Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* 2009.
