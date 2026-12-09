# LLM Fine-Tuning with LoRA and QLoRA (+ BM25 Retrieval)

Parameter-efficient fine-tuning of **Gemma-3-1B-it** for extractive question answering. The model is
trained to copy a short answer from a passage, or to reply `NOT IN CONTEXT` when the passage has no answer.
I compare a 16-bit **LoRA** run with a 4-bit **QLoRA** run under the same settings, then combine the
fine-tuned model with a **BM25 retriever**.

> Course project: WPI CS 554 (Natural Language Processing), Fall 2026, Assignment 1.
> All numbers below were measured on a single free-tier **NVIDIA T4 (16 GB)** in Google Colab.

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![PEFT](https://img.shields.io/badge/PEFT-LoRA%20%7C%20QLoRA-orange) ![Model](https://img.shields.io/badge/base-Gemma--3--1B--it-green) ![GPU](https://img.shields.io/badge/GPU-T4%2016GB-lightgrey)

---

## Results at a glance

**Fine-tuning on SQuAD v2.0** (100 held-out rows: EM/F1 on the 50 answerable rows, abstain % on the 50 no-answer rows)

| System | Exact Match | F1 | Abstains when no answer | Trainable params | Loaded weights | Peak training VRAM | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base Gemma-3-1B-it | 64.0 | 79.4 | 24.0 % | – | – | – | – |
| **LoRA r=8** (16-bit base) | **74.0** | **80.1** | **74.0 %** | 6.52 M (0.65 %) | 1.86 GB | 9.76 GB | 9.9 min |
| **QLoRA r=8** (4-bit NF4 base) | 66.0 | 73.8 | **74.0 %** | 6.52 M | **1.47 GB** | **9.00 GB** | 11.6 min |

**Retrieval on a 150-question SciQ science set** (12,241 paragraphs, BM25)

| Setting | Recall@k | Exact Match | F1 |
|---|---:|---:|---:|
| No retrieval (closed book) | – | 0.7 | 3.2 |
| **BM25 top-1** | 77.3 | **80.7** | 82.7 |
| BM25 top-3 | 91.3 | 69.3 | 75.8 |
| BM25 top-5 | 93.3 | 58.7 | 69.9 |
| Gold paragraph (oracle) | 100.0 | 93.3 | 94.6 |

**Key findings**

1. **LoRA taught the model to say "I don't know".** Refusals on unanswerable questions rose from 24 % to 74 %, and Exact Match rose by 10 points (64 → 74). Training only **0.65 %** of the parameters was enough.
2. **4-bit does not mean 4× cheaper training.** QLoRA cut the loaded model from 1.86 GB to 1.47 GB, but peak training memory fell only from 9.76 GB to 9.00 GB. Activations, adapter gradients and optimizer state are not quantized. QLoRA was also slower (11.6 vs 9.9 min), most likely because the 4-bit weights must be de-quantized during every forward and backward pass. Its accuracy was lower too (EM 66 vs 74).
3. **More retrieved text is not better for a 1B model.** Recall rises with k, but Exact Match falls from 80.7 (top-1) to 58.7 (top-5). On the 116 questions where the gold paragraph was already ranked first, 38 correct answers became wrong when four extra passages were added.
4. **Retrieval moved the score far more than fine-tuning did.** Adding BM25 top-1 raised EM by about 80 points; switching to the LoRA model changed it by −1.4 points (with retrieval) and +2.6 points (without). The fine-tuned model replaced 9 wrong guesses with refusals on retrieval misses. Some of those refusals were themselves errors: a non-gold passage sometimes still contained the answer.

Full analysis: [docs/findings.md](docs/findings.md) · Source of every number: [docs/RESULTS_PROVENANCE.md](docs/RESULTS_PROVENANCE.md)

---

## How it works

```mermaid
flowchart LR
    subgraph Data
        S[SQuAD v2.0] --> B["Build splits<br/>700 answerable + 300 no-answer (train)<br/>50 + 50 (eval)"]
    end
    subgraph Fine-tuning
        B --> F["Chat-format prompt<br/>+ answer tokens<br/>(prompt masked with -100)"]
        F --> L["LoRA r=8<br/>16-bit Gemma-3-1B-it"]
        F --> Q["QLoRA r=8<br/>4-bit NF4 Gemma-3-1B-it"]
    end
    subgraph Evaluation
        L --> E["Greedy decoding<br/>EM · F1 · abstain %"]
        Q --> E
    end
    subgraph Retrieval
        C[SciQ paragraphs] --> R[BM25 index]
        R --> P["Top-k passages<br/>numbered [1]..[k]"]
        P --> G["2 × 2 grid<br/>Base / LoRA × no RAG / RAG"]
        L --> G
    end
```

### 1. Data
- **Answerable rows**: SQuAD v2.0 questions whose first gold answer has at most 8 words. The target is that span.
- **No-answer rows**: questions SQuAD marks as unanswerable, plus "wrong-context" rows. A wrong-context row pairs a question with another paragraph from the same article that contains none of its gold answers. The target is `NOT IN CONTEXT`.
- Train 1,000 rows (996 after the 512-token length filter), validation 50 rows, evaluation 100 rows.

### 2. Training data format (answer-only supervision)
Each example is the chat-formatted prompt followed by the answer and Gemma's `<end_of_turn>` token. Every prompt position gets the label `-100`, so the loss covers only the answer tokens and the end-of-turn token. That is the behaviour we want to change ([features.py](src/lora_qlora/features.py)).

### 3. LoRA vs QLoRA

| | LoRA | QLoRA |
|---|---|---|
| Frozen base weights | bfloat16 (as saved) | 4-bit **NF4**, double quantization |
| Compute dtype | bf16/fp16 | float16 (weights de-quantized on the fly) |
| Adapter | rank 8, α = 16, dropout 0.05 | identical |
| Target modules | `q,k,v,o,gate,up,down_proj` (all attention + MLP projections) | identical |
| Trainable parameters | 6,522,880 | 6,522,880 |

Shared training settings: 3 epochs, learning rate 2e-4, batch size 2 × 16 gradient-accumulation steps (effective 32), fp16 on T4, seed 42 ([configs/train_r8.json](configs/train_r8.json)).

**Loss curves** (train loss 2.915 → 0.203 for LoRA, 3.682 → 0.188 for QLoRA):

| LoRA r=8 | QLoRA r=8 |
|---|---|
| ![LoRA loss](assets/loss_lora_r8.png) | ![QLoRA loss](assets/loss_qlora_r8.png) |

### 4. Retrieval-augmented generation
BM25 (`rank_bm25`) indexes 12,241 science paragraphs. For each question, the top-k paragraphs are numbered `[1]..[k]` and placed in the same QA prompt. The retriever is scored with Recall@k and the generator with EM/F1. The last experiment is a 2 × 2 grid: {base, LoRA} × {no retrieval, BM25 top-1}.

---

## Repository layout

```
├── src/lora_qlora/
│   ├── data.py          # SQuAD v2.0 splits (answerable / unanswerable / wrong-context)
│   ├── prompts.py       # QA, closed-book and RAG prompt templates; chat-template encoding
│   ├── features.py      # answer-only label masking, padding collator
│   ├── modeling.py      # load base, setup_lora, setup_qlora (NF4 + double quant), load adapter
│   ├── training.py      # Hugging Face Trainer loop, timing, peak VRAM, loss plot
│   ├── generation.py    # batched greedy generation through the chat template
│   ├── evaluation.py    # EM / F1 / abstain % on the eval split
│   ├── metrics.py       # SQuAD-style normalisation, EM, token F1, refusal detection
│   ├── rag.py           # BM25 retriever, Recall@k, RAG prompts
│   └── rag_eval.py      # scoring for closed-book / top-k / oracle settings
├── scripts/             # train.py · evaluate.py · rag_eval.py · build_sciq_library.py
├── configs/train_r8.json
├── notebooks/colab_quickstart.ipynb
├── results/             # measured numbers (JSON) from the course run
├── assets/              # loss curves from the course run
├── docs/                # findings, provenance, attribution, model card
└── tests/               # CPU unit tests (no model download)
```

## Setup

```bash
git clone https://github.com/machackgo/llm-fine-tuning-lora-qlora.git
cd llm-fine-tuning-lora-qlora
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Gemma is a gated model. Accept the license at <https://huggingface.co/google/gemma-3-1b-it>, create a **read** token, and log in:

```bash
huggingface-cli login            # or: export HF_TOKEN=...   (see .env.example; never commit the token)
```

QLoRA needs a CUDA GPU (bitsandbytes). Everything was designed for a 16 GB T4, which is available free in Colab. To run on Colab, open [notebooks/colab_quickstart.ipynb](notebooks/colab_quickstart.ipynb).

## Reproduce

```bash
# unit tests (CPU, ~1 s, no downloads)
pytest -q

# fine-tune and evaluate (GPU; about 10-12 min each on a T4)
python scripts/train.py --method lora  --out runs/lora
python scripts/train.py --method qlora --out runs/qlora

# evaluate the base model or any adapter
python scripts/evaluate.py
python scripts/evaluate.py --adapter runs/lora/adapter

# retrieval: build a library from public SciQ, then run the five settings and the 2 x 2 grid
python scripts/build_sciq_library.py --out data/sciq_library.json
python scripts/rag_eval.py --library data/sciq_library.json --adapter runs/lora/adapter --k 1
```

**What will and will not match the table above**
- The SQuAD splits follow the same protocol and seed. I checked that `data.py` rebuilds the course evaluation split exactly (100/100 rows). The instruction text was reworded, though, and wording matters. Running `scripts/evaluate.py` with the released LoRA adapter on a Mac gave EM 70.0 / F1 79.4 / abstain 68 %. With the original training prompt, a CPU re-check of the same adapter gave EM 74.0 / F1 81.1 / abstain 72 %.
- The 150-question SciQ "hard" subset was curated by the course staff and is not redistributed. They selected questions the base model answered wrong closed-book but right with the gold paragraph. `build_sciq_library.py` builds a library from public SciQ instead, so retrieval numbers will differ, and closed-book scores will be much higher on unfiltered questions.
- GPU type, library versions and batch padding change timings and can change greedy outputs.

## Limitations

- **Small evaluation sets.** 50 + 50 SQuAD rows and 150 SciQ questions, from one training run per method. One question is worth 2 EM points on the SQuAD table, so the small differences (for example F1 79.4 vs 80.1) are within noise.
- **Over-refusal.** LoRA refused 3 answerable questions that the base model had answered. In the retrieval grid it refused some questions whose answer *was* in a non-gold passage.
- **QLoRA result is one data point.** The accuracy gap (EM 66 vs 74) and the slowdown come from a single T4 run, not a tuned comparison.
- **Prompt sensitivity.** The adapter scores about 4 EM points lower when the instruction is reworded (70 vs 74 on the same rows), so it partly learned the exact prompt.
- **Exact Match is strict.** Correct answers worded differently from the gold span get EM = 0. F1 gives partial credit.
- **Fixed hyperparameters.** The course fixed rank, learning rate and epochs; no tuning was done.

## Model weights

The trained LoRA adapter (25 MB) is on Hugging Face: **[MOHDMUBASHIR/gemma-3-1b-it-squad2-lora-r8](https://huggingface.co/MOHDMUBASHIR/gemma-3-1b-it-squad2-lora-r8)** (model card: [docs/MODEL_CARD.md](docs/MODEL_CARD.md)). I checked that it loads from the Hub and reproduces the reported behaviour. The QLoRA adapter was not saved after the course run, so only the LoRA adapter is available.

```bash
python scripts/evaluate.py --adapter MOHDMUBASHIR/gemma-3-1b-it-squad2-lora-r8
```

## Attribution

- **Course**: WPI CS 554 NLP, Fall 2026. The course staff designed the assignment: task design, fixed hyperparameters, the data-split protocol and the SciQ hard set. This repository is my own re-implementation; the course notebook and data files are not included. See [docs/attribution.md](docs/attribution.md).
- **Model**: [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it), used under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- **Data**: [SQuAD v2.0](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0), [SciQ](https://huggingface.co/datasets/allenai/sciq) (CC BY-NC 3.0).
- **Libraries**: Hugging Face Transformers, PEFT, bitsandbytes, Datasets, rank_bm25.
- **Methods**: Hu et al., *LoRA* (2021); Dettmers et al., *QLoRA* (2023); Robertson & Zaragoza, *BM25* (2009).

## AI assistance

This portfolio repository was prepared with the help of an AI coding assistant (Claude Code, Anthropic). The assistant helped re-implement the pipeline as a package, write the tests and documentation, and make the charts. I reviewed the code and checked it against the original run: it rebuilds the course evaluation split exactly and re-scores the released adapter. All reported results come from my original course run on a Colab T4.

## License

Code: MIT (see [LICENSE](LICENSE)). The license covers only the code in this repository, not Gemma weights or the datasets.

Author: **Mohammed Mubashir Uddin Faraz** · Worcester Polytechnic Institute
