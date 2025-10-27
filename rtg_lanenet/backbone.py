
from typing import Dict
import torch
import torch.nn as nn

try:
    from torchvision.models import resnet18, resnet34
except Exception:
    resnet18 = resnet34 = None  # type: ignore

class ResNetBackbone(nn.Module):
    def __init__(self, name: str = "resnet34", pretrained: bool = True):
        super().__init__()
        if name == "resnet18":
            assert resnet18 is not None, "torchvision not available"
            net = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        elif name == "resnet34":
            assert resnet34 is not None, "torchvision not available"
            net = resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        else:
            raise ValueError("Unsupported backbone")

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.layer1 = net.layer1  # 1/4
        self.layer2 = net.layer2  # 1/8
        self.layer3 = net.layer3  # 1/16
        self.layer4 = net.layer4  # 1/32

        self.out_channels = {
            "l1": list(self.layer1.children())[-1].conv2.out_channels,
            "l2": list(self.layer2.children())[-1].conv2.out_channels,
            "l3": list(self.layer3.children())[-1].conv2.out_channels,
            "l4": list(self.layer4.children())[-1].conv2.out_channels,
        }

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.stem(x)            # /2
        x = self.pool(x)            # /4
        l1 = self.layer1(x)         # /4
        l2 = self.layer2(l1)        # /8
        l3 = self.layer3(l2)        # /16
        l4 = self.layer4(l3)        # /32
        return {"l1": l1, "l2": l2, "l3": l3, "l4": l4}
