"""Build a BM25 library from the public SciQ dataset (allenai/sciq, CC BY-NC 3.0).

Every distinct non-empty support paragraph becomes one library entry; every question that has a
support paragraph becomes one evaluation question whose gold_doc is that paragraph's id.

Note: the course experiment used a 150-question "hard" subset curated by the course staff
(questions the model got wrong closed-book but right with the gold paragraph). That subset is not
redistributed here, so numbers from this library will differ from the README results.

  python scripts/build_sciq_library.py --split test --max-questions 150 --out data/sciq_library.json
"""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-questions", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/sciq_library.json")
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("allenai/sciq")
    corpus, doc_id, questions = [], {}, []
    for split in ("train", "validation", "test"):
        for r in ds[split]:
            para = r["support"].strip()
            if para and para not in doc_id:
                doc_id[para] = len(corpus)
                corpus.append(para)
    for r in ds[args.split]:
        para = r["support"].strip()
        if para:
            questions.append({"question": r["question"], "answers": [r["correct_answer"]], "gold_doc": doc_id[para]})
    random.Random(args.seed).shuffle(questions)
    questions = questions[: args.max_questions]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"corpus": corpus, "questions": questions}))
    print(f"library: {len(corpus)} paragraphs | questions: {len(questions)} -> {args.out}")


if __name__ == "__main__":
    main()
