"""Evaluate the base model or a saved adapter on the 100-row SQuAD v2.0 eval split.

  python scripts/evaluate.py                         # base model
  python scripts/evaluate.py --adapter runs/lora/adapter
  python scripts/evaluate.py --adapter <hf-user>/<adapter-repo>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lora_qlora import data, modeling  # noqa: E402
from lora_qlora.evaluation import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model-id", default=modeling.MODEL_ID)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default=None, help="optional JSON file for per-row records")
    args = ap.parse_args()

    rows = data.load_squad_v2_splits()["eval"]
    tok = modeling.load_tokenizer(args.model_id)
    model = modeling.load_adapter(args.adapter, args.model_id) if args.adapter else modeling.load_base(args.model_id)
    summary, records = evaluate(model, tok, rows, batch_size=args.batch_size)
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "records": records}, indent=1))


if __name__ == "__main__":
    main()
