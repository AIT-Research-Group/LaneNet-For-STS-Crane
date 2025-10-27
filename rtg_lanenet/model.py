
from typing import Dict
import torch
import torch.nn as nn
from .config import PortLaneNetConfig
from .backbone import ResNetBackbone
from .blocks import AdaptiveCANetRow, ConvBNReLU
from .efl import EFLNetwork
from .heads import RowWiseHead

class PortLaneNet(nn.Module):
    def __init__(self, cfg: PortLaneNetConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = ResNetBackbone(cfg.backbone, pretrained=cfg.pretrained)

        # Attention
        self.att1 = AdaptiveCANetRow(self.backbone.out_channels["l1"])  # 1/4
        self.att2 = AdaptiveCANetRow(self.backbone.out_channels["l2"])  # 1/8
        self.att3 = AdaptiveCANetRow(self.backbone.out_channels["l3"])  # 1/16

        # EFL
        self.efl = EFLNetwork(
            c1=self.backbone.out_channels["l1"],
            c2=self.backbone.out_channels["l2"],
            c3=self.backbone.out_channels["l3"],
            out_c=128,
        )

        # Row-wise head on fused features
        self.fuse_proj = ConvBNReLU(self.backbone.out_channels["l1"], 128, k=1)
        self.row_head = RowWiseHead(in_c=128, num_lanes=cfg.num_lanes, num_rows=cfg.num_rows, num_cols=cfg.num_cols)

        # Auxiliary head on EFL features
        self.efl_head = RowWiseHead(in_c=128, num_lanes=cfg.num_lanes, num_rows=cfg.num_rows, num_cols=cfg.num_cols)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.backbone(x)
        l1 = self.att1(feats["l1"])
        l2 = self.att2(feats["l2"])
        l3 = self.att3(feats["l3"])

        f_efl = self.efl(l1, l2, l3)
        f_row = self.fuse_proj(l1) + f_efl

        logits_main = self.row_head(f_row)
        logits_efl  = self.efl_head(f_efl)
        return {"logits_main": logits_main, "logits_efl": logits_efl}
