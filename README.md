
# RTG_LaneNet (Modular)

Reference PyTorch implementation for **RTG lane detection** inspired by:

> *PortLaneNet: Enhancing Port RTG Lane Detection with Explicit Feature Learning Network*

This repository splits the original single-file script into a clean Python package.

## Install

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
python examples/train_step.py
```

It runs a minimal training step on dummy tensors and prints the losses.

## Package Layout

```
rtg_lanenet/
  rtg_lanenet/
    __init__.py
    backbone.py
    blocks.py
    config.py
    efl.py
    heads.py
    infer.py
    losses.py
    model.py
  examples/
    train_step.py
```

## License

MIT
