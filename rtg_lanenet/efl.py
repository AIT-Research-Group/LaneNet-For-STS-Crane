
import torch
import torch.nn.functional as F
from .blocks import ConvBNReLU

class EFLNetwork(torch.nn.Module):
    def __init__(self, c1: int, c2: int, c3: int, out_c: int = 128):
        super().__init__()
        self.proj1 = ConvBNReLU(c1, out_c, k=1)
        self.proj2 = ConvBNReLU(c2, out_c, k=1)
        self.proj3 = ConvBNReLU(c3, out_c, k=1)
        self.mix = ConvBNReLU(out_c * 4, out_c, k=3)

    def forward(self, f1_4: torch.Tensor, f1_8: torch.Tensor, f1_16: torch.Tensor) -> torch.Tensor:
        H4, W4 = f1_4.shape[-2:]
        e1 = self.proj1(f1_4)
        e2 = F.interpolate(self.proj2(f1_8), size=(H4, W4), mode="bilinear", align_corners=False)
        e3 = F.interpolate(self.proj3(f1_16), size=(H4, W4), mode="bilinear", align_corners=False)
        e_ave = (e1 + e2 + e3) / 3.0
        e_cat = torch.cat([e1, e2, e3, e_ave], dim=1)
        f_efl = self.mix(e_cat)
        return f_efl
