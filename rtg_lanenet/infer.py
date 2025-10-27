
from typing import Dict, Tuple
import torch
import torch.nn.functional as F

@torch.no_grad()
def infer_locations(logits: torch.Tensor) -> torch.Tensor:
    """logits: (B, C, h, w+1) -> (B, C, h) expected location (float)"""
    B, C, h, K = logits.shape
    w = K - 1
    prob = F.softmax(logits[..., :w], dim=-1)
    idx = torch.arange(w, device=logits.device, dtype=prob.dtype)
    loc = (prob * idx).sum(dim=-1)
    return loc

@torch.no_grad()
def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, ks=(1, 2, 3)) -> Dict[str, float]:
    pred = infer_locations(logits)
    errs = (pred - targets.float()).abs()
    out = {}
    for k in ks:
        out[f"top{k}"] = (errs < k).float().mean().item()
    return out
