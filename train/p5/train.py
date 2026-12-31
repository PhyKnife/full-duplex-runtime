"""P5 LoRA 训练核心：加权 SFT CE + KL(student || base) 锚定，仅更新 LoRA 参数。"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from train.p5.lora import set_lora_enabled


@dataclass
class TrainConfig:
    r: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    lr: float = 2e-4
    weight_decay: float = 0.0
    epochs: int = 2
    max_len: int = 768
    grad_accum: int = 4
    kl_coef: float = 0.1
    seed: int = 0
    grad_checkpointing: bool = False
    max_examples: int = 0


def _render_prompt(tokenizer, messages: list[dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        parts = [m["role"] + ": " + m["content"] for m in messages]
        return "\n".join(parts) + "\nassistant:"


def _render_full(tokenizer, messages: list[dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False)
    except Exception:
        return _render_prompt(tokenizer, messages[:-1]) + messages[-1]["content"] + "\n"


def encode_example(tokenizer, messages: list[dict[str, str]], max_len: int) -> dict:
    """返回 input_ids/labels（只对 assistant 回复 token 算 loss）。"""
    prompt_text = _render_prompt(tokenizer, messages[:-1])
    full_text = _render_full(tokenizer, messages)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    # 正常情况下 full_ids 以 prompt_ids 开头；否则退化为手工拼接
    if len(full_ids) >= len(prompt_ids) and full_ids[:len(prompt_ids)] == prompt_ids:
        resp_ids = full_ids[len(prompt_ids):]
    else:
        resp_text = messages[-1]["content"]
        resp_ids = tokenizer.encode(resp_text, add_special_tokens=False)
        try:
            resp_ids = resp_ids + [int(tokenizer.convert_tokens_to_ids("<|im_end|>"))]
        except Exception:
            pass
    if len(prompt_ids) > max_len:
        prompt_ids = prompt_ids[-max_len:]
    room = max_len - len(prompt_ids)
    if room <= 0:
        resp_ids = []
    elif len(resp_ids) > room:
        resp_ids = resp_ids[:room]
    ids = list(prompt_ids) + list(resp_ids)
    labels = [-100] * len(prompt_ids) + list(resp_ids)
    return {"input_ids": ids, "labels": labels}


def build_examples(tokenizer, dataset: list[dict[str, Any]], max_len: int,
                   max_examples: int = 0) -> list[dict]:
    examples = []
    rows = dataset if not max_examples else dataset[:max_examples]
    for item in rows:
        enc = encode_example(tokenizer, item["messages"], max_len)
        if sum(1 for x in enc["labels"] if x != -100) == 0:
            continue
        examples.append({
            **enc,
            "weight": float(item.get("weight", 1.0)),
            "prompt_id": item.get("prompt_id"),
        })
    return examples


def _loss_for_example(model, torch_mod, ex: dict, device: str, kl_coef: float):
    ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
    labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    with torch.no_grad():
        set_lora_enabled(model, False)
        base_logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits
        set_lora_enabled(model, True)
        base_logp = torch.log_softmax(base_logits[:, :-1, :].float(), dim=-1)
        del base_logits
    logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits
    logp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
    del logits
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clone()
    safe_labels[~mask] = 0
    token_nll = -logp.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    denom = mask.sum().clamp(min=1)
    loss_ce = (token_nll * mask).sum() / denom
    probs = logp.exp()
    kl = (probs * (logp - base_logp)).sum(-1)
    loss_kl = (kl * mask).sum() / denom
    loss = float(ex.get("weight", 1.0)) * loss_ce + kl_coef * loss_kl
    stats = {
        "loss": float(loss.detach().item()),
        "ce": float(loss_ce.detach().item()),
        "kl": float(loss_kl.detach().item()),
        "n_response_tokens": int(mask.sum().item()),
    }
    return loss, stats


def train_adapter(
    model, tokenizer, examples: list[dict], cfg: TrainConfig,
    device: str, verbose: bool = True,
) -> dict[str, Any]:
    if cfg.kl_coef <= 0:
        raise ValueError("KL 锚定是必选项：kl_coef 必须 > 0")
    torch.manual_seed(cfg.seed)
    if cfg.grad_checkpointing:
        try:
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        except Exception as exc:
            print("gradient checkpointing 开启失败，忽略:", exc)
    try:
        model.config.use_cache = False
    except Exception:
        pass
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    t0 = time.time()
    history: list[dict[str, float]] = []
    step = 0
    opt.zero_grad(set_to_none=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    for epoch in range(cfg.epochs):
        order = torch.randperm(len(examples)).tolist()
        for k, idx in enumerate(order):
            model.train()
            loss, stats = _loss_for_example(model, torch, examples[idx], device, cfg.kl_coef)
            (loss / max(1, cfg.grad_accum)).backward()
            stats["epoch"] = epoch + 1
            stats["prompt_id"] = examples[idx].get("prompt_id")
            stats["weight"] = examples[idx].get("weight", 1.0)
            history.append(stats)
            if (k + 1) % cfg.grad_accum == 0 or (k + 1) == len(order):
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if verbose and step % 5 == 0:
                    recent = history[-cfg.grad_accum:]
                    print("[p5] epoch %d step %d loss=%.4f ce=%.4f kl=%.4f |g|=%.3f" % (
                        epoch + 1, step,
                        sum(r["loss"] for r in recent) / len(recent),
                        sum(r["ce"] for r in recent) / len(recent),
                        sum(r["kl"] for r in recent) / len(recent), grad_norm), flush=True)
    return {
        "steps": step,
        "epochs": cfg.epochs,
        "n_examples": len(examples),
        "elapsed_s": time.time() - t0,
        "loss_mean": sum(r["loss"] for r in history) / max(1, len(history)),
        "ce_mean": sum(r["ce"] for r in history) / max(1, len(history)),
        "kl_mean": sum(r["kl"] for r in history) / max(1, len(history)),
        "last": history[-1] if history else {},
        "history": history,
    }
