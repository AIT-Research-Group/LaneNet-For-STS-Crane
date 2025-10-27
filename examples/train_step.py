
import torch
from rtg_lanenet import PortLaneNetConfig, PortLaneNet, PortLaneLoss, infer_locations

def main():
    cfg = PortLaneNetConfig(backbone="resnet18", num_lanes=4, num_rows=72, num_cols=100)
    net = PortLaneNet(cfg)
    crit = PortLaneLoss(cfg)

    B, H, W = 2, 360, 640
    x = torch.randn(B, 3, H, W)
    tgt = torch.randint(low=0, high=cfg.num_cols + 1, size=(B, cfg.num_lanes, cfg.num_rows))

    out = net(x)
    losses = crit(out, tgt)
    print({k: float(v) if torch.is_tensor(v) else v for k, v in losses.items()})

    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    opt.zero_grad()
    losses["loss_total"].backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
    opt.step()

    loc = infer_locations(out["logits_main"])
    print("pred locations shape:", tuple(loc.shape))

if __name__ == "__main__":
    main()
