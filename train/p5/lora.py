"""最小自定义 LoRA（不依赖 peft）：基座冻结，只训练 adapter；保存/加载 adapter。

- 基座权重保持原 dtype（通常 bf16）；LoRA A/B 参数为 float32；
- 前向：base(x) + dropout(x) @ A^T @ B^T * (alpha / r)；
- 支持临时关闭 LoRA（用于 KL 锚定到基座/SFT 分布）。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.dropout_p = float(dropout)
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for p in self.base.parameters():
            p.requires_grad = False
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enabled and self.r > 0:
            xf = x.to(torch.float32)
            if self.training and self.dropout_p > 0:
                xf = F.dropout(xf, p=self.dropout_p, training=True)
            delta = (xf @ self.lora_A.t()) @ self.lora_B.t()
            out = out + (delta * self.scaling).to(out.dtype)
        return out


def apply_lora(model, r: int, alpha: float, dropout: float,
               targets: tuple[str, ...] = DEFAULT_TARGETS) -> int:
    targets = tuple(targets)

    def _rec(module) -> int:
        count = 0
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name in targets and not isinstance(child, LoRALinear):
                setattr(module, name, LoRALinear(child, r, alpha, dropout))
                count += 1
            else:
                count += _rec(child)
        return count

    return _rec(model)


def lora_parameter_names(model) -> list[str]:
    return [name for name, _ in model.named_parameters()
            if "lora_A" in name or "lora_B" in name]


def freeze_non_lora(model, trainable: bool = True) -> None:
    for name, p in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            p.requires_grad = trainable
        else:
            p.requires_grad = False


def set_lora_enabled(model, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = bool(enabled)


def lora_state_dict(model) -> dict[str, torch.Tensor]:
    return {
        name: p.detach().to("cpu", dtype=torch.float32).clone()
        for name, p in model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }


def adapter_config(r: int, alpha: float, dropout: float,
                   targets: tuple[str, ...] = DEFAULT_TARGETS, base_model: str = "") -> dict:
    return {
        "format": "p5-lora-v0.1",
        "base_model": base_model,
        "r": int(r),
        "alpha": float(alpha),
        "dropout": float(dropout),
        "scaling": float(alpha) / max(1, int(r)),
        "targets": list(targets),
    }


def save_adapter(path: str | Path, model, config: dict) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = lora_state_dict(model)
    torch.save({"state_dict": sd, "config": config}, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = {
        **config,
        "path": str(path),
        "sha256": sha,
        "n_tensors": len(sd),
        "n_params": int(sum(v.numel() for v in sd.values())),
    }
    Path(str(path) + ".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def load_adapter(model, path: str | Path) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    sd = blob["state_dict"]
    apply_lora(
        model, int(cfg["r"]), float(cfg["alpha"]), float(cfg.get("dropout", 0.0)),
        tuple(cfg.get("targets", DEFAULT_TARGETS)),
    )
    params = dict(model.named_parameters())
    missing = []
    with torch.no_grad():
        for name, tensor in sd.items():
            if name not in params:
                missing.append(name)
                continue
            params[name].copy_(tensor.to(dtype=params[name].dtype))
    if missing:
        raise RuntimeError("adapter 张量未匹配: %d 个（例如 %s）" % (len(missing), missing[:3]))
    freeze_non_lora(model, trainable=False)
    return cfg
