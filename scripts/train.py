"""Train a LoRA or QLoRA adapter on the SQuAD v2.0 subset, then evaluate it.

  python scripts/train.py --method lora  --out runs/lora
  python scripts/train.py --method qlora --out runs/qlora

Needs a CUDA GPU (designed for a 16 GB T4) and access to the gated google/gemma-3-1b-it model.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lora_qlora import data, features, modeling, training  # noqa: E402
from lora_qlora.evaluation import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["lora", "qlora"], required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/train_r8.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = json.loads(Path(args.config).read_text())
    cfg = training.TrainConfig.from_json(args.config)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    splits = data.load_squad_v2_splits(seed=cfg.seed)
    tok = modeling.load_tokenizer(raw["model_id"])
    eot = modeling.end_of_turn_id(tok)
    train_f = features.build_features(tok, splits["train"], eot, cfg.max_train_len)
    val_f = features.build_features(tok, splits["val"], eot, cfg.max_train_len)
    print(f"{len(train_f)} train / {len(val_f)} val examples")

    if args.method == "lora":
        base = modeling.load_base(raw["model_id"])
        loaded_gb = base.get_memory_footprint() / 2**30
        model = modeling.setup_lora(base, raw["rank"], raw["target_modules"])
    else:
        model = modeling.setup_qlora(raw["model_id"], raw["rank"], raw["target_modules"])
        loaded_gb = model.get_memory_footprint() / 2**30
    trainable, total = modeling.count_parameters(model)
    print(f"trainable {trainable:,} / {total:,} | loaded weights {loaded_gb:.2f} GB")

    hist = training.train_adapter(model, tok, train_f, val_f, cfg, args.out)
    training.plot_loss(hist, f"{args.method.upper()} r={raw['rank']}", Path(args.out) / "loss.png")
    summary, records = evaluate(model, tok, splits["eval"])
    print(summary)
    report = {"method": args.method, "trainable": trainable, "loaded_weights_gb": round(loaded_gb, 2),
              "minutes": hist["minutes"], "peak_vram_gb": hist["peak_vram_gb"], "eval": summary,
              "train_loss_first_last": [hist["train_loss"][0][1], hist["train_loss"][-1][1]]}
    (Path(args.out) / "report.json").write_text(json.dumps(report, indent=2))
    (Path(args.out) / "eval_records.json").write_text(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
