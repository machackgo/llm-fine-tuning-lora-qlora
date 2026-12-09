# Findings

All numbers come from the course run on a Colab T4 (see [RESULTS_PROVENANCE.md](RESULTS_PROVENANCE.md)).
"EVAL[i]" is a row of the 100-row SQuAD v2.0 evaluation split. "hard[i]" is a question of the 150-question SciQ set.

## 1. Prompting: context changes the output more than wording

Without a passage, Gemma-3-1B-it answers questions with long, generic text. With the passage it gives a
grounded answer ("Strong tidal currents could tear huge areas of land into the sea"). With an added
instruction to be brief, it gives a short one. Neither prompt reliably produced `NOT IN CONTEXT` for an
unanswerable question. That is the behaviour fine-tuning had to teach.

## 2. What LoRA fine-tuning changed (SQuAD v2.0)

| | Base | LoRA r=8 | Change |
|---|---:|---:|---:|
| Exact Match (50 answerable) | 64.0 | 74.0 | +10.0 |
| F1 (50 answerable) | 79.4 | 80.1 | +0.7 |
| Abstain % (50 no-answer) | 24.0 | 74.0 | +50.0 |

- Per row (answerable: EM against all gold answers; no-answer: refusal), **32 rows improved and 2 got worse**.
- **Improved, EVAL[3]**: "What are the top 4–5% graduating students honored with?" Base said "Cum laude" (EM 0, F1 80); LoRA said "summa cum laude" (EM 100).
- **Regressed, EVAL[5]**: "Construction involves the translation of what?" Base said "designs into reality." (EM 100); LoRA said only "designs" (EM 0, F1 50). The stronger preference for short spans cut the answer too short.
- **New refusals**: 3 answerable questions the base model answered were refused by LoRA.
- EM rose far more than F1. Most of the gain is in **answer form** (the exact span, no extra words) and in **refusal behaviour**, not in finding new information.

**Why mask the prompt with -100?** If the prompt positions were supervised, the loss would also reward
predicting the instruction, passage and question. Training would no longer target only the answer.

## 3. Does 4-bit mean 75 % less of everything? (LoRA vs QLoRA)

| | LoRA | QLoRA | Change |
|---|---:|---:|---:|
| Loaded model weights | 1.86 GB | 1.47 GB | −21 % |
| Peak training VRAM | 9.76 GB | 9.00 GB | −8 % |
| Training time | 9.9 min | 11.6 min | +17 % |
| Exact Match / F1 | 74.0 / 80.1 | 66.0 / 73.8 | −8.0 / −6.3 |
| Abstain % | 74.0 | 74.0 | 0 |

- Quantization applies only to the **frozen base weights**. Activations, the LoRA adapter, its gradients and
  optimizer state stay in 16/32-bit. So peak memory falls far less than the weight file does.
- The weight footprint did not fall by 75 % either. Embeddings and norm layers are not quantized, and
  Gemma-3-1B has a large 262k-token embedding table.
- Training got **slower**, most likely because the 4-bit weights are de-quantized on every pass.
- These are single runs on one GPU type. They do not show that QLoRA is always slower or less accurate.
  At 1B parameters the model already fits in 16-bit; QLoRA pays off on models that would not fit otherwise.
- Across three separate full runs, the metrics and losses were identical; wall-clock time varied (LoRA 9.9–11.0 min, QLoRA 11.6–12.4 min).

## 4. Retrieval: more passages hurt a small generator (SciQ)

| Setting | Recall@k | EM | F1 | Abstain % |
|---|---:|---:|---:|---:|
| Closed book | 0.0 | 0.7 | 3.2 | 28.7 |
| BM25 top-1 | 77.3 | 80.7 | 82.7 | 2.7 |
| BM25 top-3 | 91.3 | 69.3 | 75.8 | 0.7 |
| BM25 top-5 | 93.3 | 58.7 | 69.9 | 2.0 |
| Oracle (gold paragraph) | 100.0 | 93.3 | 94.6 | 0.0 |

On the **116 questions with the gold paragraph at rank 1**, going from top-1 to top-5 changed 38 answers from
correct to wrong and only 3 from wrong to correct (72 stayed correct, 3 stayed wrong).
Example **hard[1]**: "Formic acid is found in the secretions of?" With the gold paragraph alone the model
answered "Stinging ants". With four extra passages (the gold one still first) it answered "where". This one
example does not show which added passage caused the error. Adding passages one at a time would test that.

**Choice: k = 1** for the combined experiment.

## 5. Fine-tuning × retrieval (2 × 2, k = 1)

| EM | No RAG | BM25 top-1 |
|---|---:|---:|
| Base | 0.7 | 80.7 |
| LoRA | 3.3 | 79.3 |

- Retrieval changes the **input x** and moved EM by about +80 points. Fine-tuning changes the **parameters θ** and moved it by +2.6 (no RAG) and −1.4 (RAG).
- The low no-RAG score does **not** prove that fine-tuning taught no facts. The no-RAG prompt still says "use only the context", so it measures compliance and refusal as much as knowledge. LoRA refused 62.7 % of these questions vs 28.7 % for the base model. A fair test would keep everything fixed and change only the prompt, asking the model to answer from its own knowledge.
- On the **34 retrieval misses** (gold paragraph not ranked first): both models got 11 right. Base made 19 wrong guesses and 4 refusals; LoRA made 10 wrong guesses and 13 refusals. **9 questions moved from a wrong guess to a refusal.**
- But a "miss" is not always unanswerable. In **hard[3]** (tap roots → "dicots") BM25 returned a non-gold paragraph
  that states "Dicots have a tap root system". The base model gave an off-target sentence; LoRA refused. Both are wrong.
  Judging RAG only by whether the gold document was retrieved hides this.

## Takeaways

1. For small models, a few thousand supervised tokens can change *behaviour* (format, refusal) a lot; *knowledge* is a different question and needs a different test.
2. QLoRA's main benefit is fitting larger models, not speed. At 1B parameters it saved memory but cost time and accuracy in this run.
3. Retrieval quality and context length need to be tuned together. Higher recall did not give higher accuracy here.
