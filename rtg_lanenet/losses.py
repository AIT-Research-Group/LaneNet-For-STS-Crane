
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import PortLaneNetConfig

class FocalLoss2D(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha, self.gamma, self.reduction = alpha, gamma, reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        B, C, H, K = logits.shape
        logits = logits.view(B * C * H, K)
        target = target.view(B * C * H)
        logp = F.log_softmax(logits, dim=-1)
        p = logp.exp()
        idx = torch.arange(logp.size(0), device=logp.device)
        logpt = logp[idx, target]
        pt = p[idx, target]
        loss = -self.alpha * (1 - pt) ** self.gamma * logpt
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

def shape_loss(logits: torch.Tensor, stride: int = 2) -> torch.Tensor:
    B, C, h, K = logits.shape
    w = K - 1
    prob = F.softmax(logits[..., :w], dim=-1)
    idx = torch.arange(w, device=logits.device, dtype=prob.dtype)
    loc = (prob * idx).sum(dim=-1)  # (B, C, h)

    eps = stride
    if h < eps + 2:
        return logits.new_tensor(0.0)

    d1 = loc[:, :, :-1 - eps] - loc[:, :, eps: -1]
    d2 = loc[:, :, 1: -eps]  - loc[:, :, 1 + eps:]
    diff = (d1 - d2).abs()
    return diff.mean()

class PortLaneLoss(nn.Module):
    def __init__(self, cfg: PortLaneNetConfig):
        super().__init__()
        self.cfg = cfg
        self.focal = FocalLoss2D(alpha=cfg.focal_alpha, gamma=cfg.focal_gamma)

    def forward(self, outputs: Dict[str, torch.Tensor], targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        lm, le = outputs["logits_main"], outputs["logits_efl"]
        L_clsm = self.focal(lm, targets)
        L_clse = self.focal(le, targets)
        L_shp  = shape_loss(le, stride=self.cfg.shape_loss_stride)
        L_efl  = L_clse + self.cfg.alpha_shape * L_shp
        L_tot  = L_clsm + self.cfg.beta_efl * L_efl
        return {
            "loss_total": L_tot,
            "loss_clsm": L_clsm.detach(),
            "loss_clse": L_clse.detach(),
            "loss_shape": L_shp.detach(),
        }
