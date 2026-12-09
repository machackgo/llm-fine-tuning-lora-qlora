"""Batched greedy generation through the chat template."""
from __future__ import annotations


def chat_generate(model, tokenizer, prompts: list[str], batch_size: int = 16, max_new_tokens: int = 32) -> list[str]:
    import torch

    model.eval()
    model.config.use_cache = True
    replies: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            convs = [[{"role": "user", "content": p}] for p in prompts[start:start + batch_size]]
            enc = tokenizer.apply_chat_template(
                convs, add_generation_prompt=True, tokenize=True, return_dict=True,
                return_tensors="pt", padding=True,
            ).to(model.device)
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
            prompt_len = enc["input_ids"].shape[1]       # left padding: every reply starts here
            replies += [tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip() for seq in out]
    return replies
