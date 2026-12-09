"""Supervised fine-tuning loop (Hugging Face Trainer) shared by the LoRA and QLoRA runs."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    epochs: int = 3
    learning_rate: float = 2e-4
    per_device_batch_size: int = 2
    grad_accum_steps: int = 16          # effective batch size 32
    max_train_len: int = 512
    logging_steps: int = 5
    seed: int = 42

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        data = json.loads(Path(path).read_text())
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def training_arguments(cfg: TrainConfig, output_dir: str):
    import torch
    from transformers import TrainingArguments

    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8   # T4 -> fp16
    fp16 = torch.cuda.is_available() and not bf16
    return TrainingArguments(
        output_dir=output_dir, num_train_epochs=cfg.epochs, learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_batch_size, per_device_eval_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps, bf16=bf16, fp16=fp16,
        logging_steps=cfg.logging_steps, logging_first_step=True, eval_strategy="epoch",
        save_strategy="no", report_to=[], seed=cfg.seed,
    )


def train_adapter(model, tokenizer, train_features, val_features, cfg: TrainConfig, output_dir: str) -> dict:
    """Train, save the adapter to output_dir/adapter and return timing, memory and loss history."""
    import torch
    from datasets import Dataset
    from transformers import Trainer

    from .features import collate

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer = Trainer(
        model=model, args=training_arguments(cfg, output_dir),
        train_dataset=Dataset.from_list(train_features), eval_dataset=Dataset.from_list(val_features),
        data_collator=lambda b: collate(b, tokenizer.pad_token_id),
    )
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    adapter_dir = Path(output_dir) / "adapter"
    model.save_pretrained(adapter_dir)
    logs = trainer.state.log_history
    return {
        "minutes": round(minutes, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
        "train_loss": [(x["step"], x["loss"]) for x in logs if "loss" in x],
        "eval_loss": [(x["step"], x["eval_loss"]) for x in logs if "eval_loss" in x],
        "adapter_dir": str(adapter_dir),
        "config": asdict(cfg),
    }


def plot_loss(history: dict, title: str, path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(5, 3))
    plt.plot(*zip(*history["train_loss"]), label="train")
    if history["eval_loss"]:
        plt.plot(*zip(*history["eval_loss"]), "o-", label="validation")
    plt.title(title); plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=120); plt.close()
