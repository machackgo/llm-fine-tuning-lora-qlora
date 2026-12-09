# Results provenance

Every number in the README and in `results/*.json` was copied from the saved outputs of the executed course
notebook. The notebook is course material and is not redistributed. The table below records where each number
appears, so that it can be checked against the original artifact on request.

**Source artifact**: executed course notebook `CS554_ASSIGNMENT_1_STUDENT` (Colab, NVIDIA T4, torch 2.11.0+cu128,
transformers 5.16.1, peft 0.20.0, bitsandbytes 0.50.2, datasets 5.0.1), final run,
SHA-256 `79f6e1ccce023d5d2168be2c0649df7d29d0506b46c443cfd0bcc9bcddeb8a08`.

| Number(s) | Where it appears in the notebook output |
|---|---|
| Base EM 64.0 / F1 79.4 / abstain 24.0 | Task 2 "Evaluate Base" cell: `[Base] ... {'EM': 64.0, 'F1': 79.4, 'abstain %': 24.0}` |
| LoRA trainable 6,522,880 / 1,006,408,832 = 0.65 %, loaded 1.86 GB | Run A cell, first printed line |
| LoRA loss 2.915 → 0.203; 9.9 min; peak VRAM 9.76 GB | Run A cell: `loss ...`, `{'trainable': 6522880, 'minutes': 9.9, 'peak VRAM GB': 9.76}` |
| LoRA EM 74.0 / F1 80.1 / abstain 74.0 | Run A cell: `[LoRA r=8] ...` |
| QLoRA trainable 6,522,880 / 657,527,936 = 0.99 %, loaded 1.47 GB | Run B cell, first printed line |
| QLoRA loss 3.682 → 0.188; 11.6 min; peak VRAM 9.00 GB | Run B cell |
| QLoRA EM 66.0 / F1 73.8 / abstain 74.0 | Run B cell: `[QLoRA r=8] ...` |
| 32 improved / 2 regressed (ids 5, 37); 3 new refusals | Task 2 results cell: `LoRA improves: count = 32`, `LoRA regresses: count = 2`, `4. New refusals: 3` |
| 996 train / 50 val examples | Task 2.1 cell output |
| Recall@1/3/5 = 77.3 / 91.3 / 93.3 | Task 3.2 cell output |
| Five-setting RAG table | Task 3 "Evaluate five retrieval settings" cell table |
| 116 hit@1; 72 / 38 / 3 / 3 transitions | Task 3 paired hit@1 cell tables |
| 2 × 2 grid (0.7 / 80.7 / 3.3 / 79.3, F1, abstain) | Task 4.2 cell tables |
| 34 misses; 11/4/19 vs 11/13/10; 9 wrong→abstain | Task 4 hit/miss cell tables |
| Library 12,241 paragraphs, 150 questions | Task 3 upload cell output |
| Metrics identical across three full runs; minutes 9.9–11.0 / 11.6–12.4 | Same cells in three earlier saved executions of the notebook |
| Example rows EVAL[3], EVAL[5], hard[1], hard[3] | Viewer cells (`show_squad_evidence`, `show_rag_evidence`, `show_grid_evidence`) |

**Adapter artifact**: `adapter_lora.zip` saved by the notebook's backup cell after Run A. `adapter_model.safetensors`
SHA-256 `a22844d0485690b29600b5ed379c920734be7315234afc10fe0aade56f5d8b44` (identical in all five downloaded copies).
The QLoRA adapter was not downloaded and is not available.

**Independent re-check**: see the "CPU re-evaluation" section of [MODEL_CARD.md](MODEL_CARD.md).

## Re-checks run for this repository (Dec 9, 2026; no training, no GPU)

| Check | Result |
|---|---|
| `data.py` rebuilds the course evaluation split | 100 / 100 rows identical (kind + all gold answers; first questions match) |
| Released adapter, original course prompt, fp32 CPU | Base EM 62.0 / F1 79.1 / abstain 24.0; LoRA EM 74.0 / F1 81.1 / abstain 72.0; 6,522,880 LoRA parameters attached |
| Released adapter through this repo's `scripts/evaluate.py` (reworded prompt), Mac | LoRA EM 70.0 / F1 79.4 / abstain 68.0 |

The re-checks agree with the T4 results within 1–2 rows when the prompt is the same. They show that the adapter is
sensitive to the instruction wording.
