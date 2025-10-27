
import torch
import torch.nn as nn
import torch.nn.functional as F
from .blocks import ConvBNReLU

class RowWiseHead(nn.Module):
    def __init__(self, in_c: int, num_lanes: int, num_rows: int, num_cols: int):
        super().__init__()
        self.C = num_lanes
        self.h = num_rows
        self.w = num_cols
        hidden = 128

        self.reduce = ConvBNReLU(in_c, hidden, k=1)
        self.classifier = nn.Conv2d(hidden, self.C * (self.w + 1), kernel_size=1)

    def forward(self, feat_1_4: torch.Tensor) -> torch.Tensor:
        b, c, h4, w4 = feat_1_4.shape
        x = self.reduce(feat_1_4)
        x = F.interpolate(x, size=(self.h, self.w), mode="bilinear", align_corners=False)
        logits = self.classifier(x)  # (B, C*(w+1), h, w)
        logits = logits.view(b, self.C, (self.w + 1), self.h, self.w)
        logits = logits.mean(dim=-1)  # (B, C, w+1, h)
        logits = logits.permute(0, 1, 3, 2).contiguous()  # (B, C, h, w+1)
        return logits
