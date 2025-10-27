
from dataclasses import dataclass

@dataclass
class PortLaneNetConfig:
    backbone: str = "resnet34"
    num_lanes: int = 4
    num_rows: int = 72  # h
    num_cols: int = 100 # w
    shape_loss_stride: int = 2  # epsilon
    alpha_shape: float = 0.5    # weight for shape loss inside EFL loss
    beta_efl: float = 1.0       # weight for EFL branch loss in total
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    pretrained: bool = True
