"""Compare closed-book, BM25 top-1/3/5 and oracle prompts, optionally with a LoRA adapter (2 x 2 grid).

  python scripts/rag_eval.py --library data/sciq_library.json
  python scripts/rag_eval.py --library data/sciq_library.json --adapter runs/lora/adapter --k 1
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lora_qlora import modeling, rag  # noqa: E402
from lora_qlora.rag_eval import score_setting  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True, help="JSON with corpus + questions (see src/lora_qlora/rag.py)")
    ap.add_argument("--adapter", default=None, help="if given, also run the fine-tuned model (2 x 2 grid)")
    ap.add_argument("--k", type=int, default=1, help="top-k used in the 2 x 2 grid")
    ap.add_argument("--out", default="rag_results.json")
    args = ap.parse_args()

    corpus, questions = rag.load_library(args.library)
    retriever = rag.BM25Retriever(corpus)
    for q in questions:
        q["retrieved"] = retriever.retrieve(q["question"], 5)
    recalls = {f"Recall@{k}": round(rag.recall_at_k(questions, k), 1) for k in (1, 3, 5)}
    print(recalls)

    tok = modeling.load_tokenizer()
    base = modeling.load_base()
    results = {"recall": recalls, "settings": {}}
    for name, k in (("closed-book", 0), ("BM25 top-1", 1), ("BM25 top-3", 3), ("BM25 top-5", 5)):
        results["settings"][name], _ = score_setting(base, tok, questions, [rag.make_prompt(q, corpus, k) for q in questions], k)
        print(name, results["settings"][name])
    results["settings"]["oracle"], _ = score_setting(base, tok, questions, [rag.oracle_prompt(q, corpus) for q in questions], None)
    print("oracle", results["settings"]["oracle"])

    if args.adapter:
        del base
        ft = modeling.load_adapter(args.adapter)
        grid = {}
        for setting, k in (("no RAG", 0), (f"BM25 top-{args.k}", args.k)):
            grid[f"Fine-tuned / {setting}"], _ = score_setting(ft, tok, questions, [rag.make_prompt(q, corpus, k) for q in questions], k)
            print(f"Fine-tuned / {setting}", grid[f"Fine-tuned / {setting}"])
        results["fine_tuned"] = grid
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
