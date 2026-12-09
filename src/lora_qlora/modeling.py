"""Model loading and adapter setup for LoRA (16-bit base) and QLoRA (4-bit NF4 base)."""
from __future__ import annotations

MODEL_ID = "google/gemma-3-1b-it"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_tokenizer(model_id: str = MODEL_ID):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"          # left padding for batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def end_of_turn_id(tokenizer) -> int:
    """Gemma closes every chat turn with <end_of_turn>; fall back to EOS for other models."""
    tid = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if tid is None or tid == tokenizer.unk_token_id:
        tid = tokenizer.eos_token_id
    return tid


def load_base(model_id: str = MODEL_ID, device_map="auto"):
    """Load the base model in its saved 16-bit dtype. Gemma uses eager attention."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        model_id, dtype="auto", device_map=device_map, attn_implementation="eager"
    )


def lora_config(rank: int = 8, dropout: float = 0.05, target_modules=None):
    from peft import LoraConfig

    return LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=dropout, bias="none",
        task_type="CAUSAL_LM", target_modules=list(target_modules or TARGET_MODULES),
    )


def setup_lora(base_model, rank: int = 8, target_modules=None):
    """Freeze the base model and attach trainable rank-r adapters to every attention and MLP projection."""
    from peft import get_peft_model

    return get_peft_model(base_model, lora_config(rank, target_modules=target_modules))


def setup_qlora(model_id: str = MODEL_ID, rank: int = 8, target_modules=None):
    """QLoRA: the same adapter on a fresh base whose frozen weights are stored as 4-bit NF4.

    Double quantization also compresses the per-block scaling constants; matrix multiplications
    run in float16 after on-the-fly de-quantization. Requires a CUDA GPU (bitsandbytes).
    """
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, device_map="auto", attn_implementation="eager"
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    return setup_lora(base, rank, target_modules)


def count_parameters(model) -> tuple[int, int]:
    """(trainable, total). Note: 4-bit weights are packed, so totals are not comparable across LoRA/QLoRA."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def load_adapter(adapter_dir_or_repo: str, model_id: str = MODEL_ID, device_map="auto"):
    """Fresh base model + saved LoRA adapter (local folder or Hugging Face repo id)."""
    from peft import PeftModel

    return PeftModel.from_pretrained(load_base(model_id, device_map), adapter_dir_or_repo)
