
import torch
import torch.nn as nn

class ConvBNReLU(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, p=None, groups: int = 1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(cin, cout, k, s, p, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class AdaptiveCANetRow(nn.Module):
    """Horizontal-only coordinate attention.
    - Vertical mean pooling -> (B, C, W)
    - 1x1 conv -> BN -> ReLU -> 1x1 conv -> sigmoid -> broadcast to (B, C, H, W)
    """
    def __init__(self, channels: int, reduction: int = 32):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.conv1 = nn.Conv1d(channels, hidden, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        s = x.mean(dim=2)  # (B, C, W)
        y = self.conv2(self.act(self.bn1(self.conv1(s))))  # (B, C, W)
        g = torch.sigmoid(y).unsqueeze(2).expand(-1, -1, h, -1)
        return x * g
