"""Networks by name, and their inference on numpy images. All but the U-Net are loaded from their official repositories."""
import importlib.util

import numpy as np
import torch

from paths import EXTERNAL
from unet import UNet

OFFICIAL = {"sfin": ("SFIN/sfin.py", "SFIN"), "sffn": ("SFFN/convFuse.py", "Net"), "scgn": ("SCGN/convLast_std.py", "Net"),
            "atomsegnet": ("AtomSegNet/mypackage/model/unet_standard.py", "NestedUNet")}


def build(name):
    if name == "unet":
        return UNet(1)
    file, network = OFFICIAL[name]
    spec = importlib.util.spec_from_file_location(name, EXTERNAL / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "FourierUnit"):
        forward = module.FourierUnit.forward

        def forward_float32(self, x):                       # cuFFT does not support bf16
            with torch.autocast("cuda", enabled=False):
                return forward(self, x.float())
        module.FourierUnit.forward = forward_float32
    return getattr(module, network)()


@torch.no_grad()
def apply(net, x, batch=8):
    """Restores images x of shape (n, H, W)."""
    out = [net(torch.as_tensor(x[i:i + batch], dtype=torch.float32, device="cuda")[:, None])[:, 0].cpu().numpy()
           for i in range(0, len(x), batch)]
    return np.concatenate(out)


def apply_tiled(f, x, size=256, step=128):
    """Restores a square image with f, which works on (n, size, size) tiles; overlapping tiles are blended with cos2 weights."""
    w = np.sin(np.pi * (np.arange(size) + 0.5) / size) ** 2
    w = np.outer(w, w) + 1e-6
    assert (len(x) - size) % step == 0, len(x)
    corners = [(i, j) for i in range(0, len(x) - size + 1, step) for j in range(0, len(x) - size + 1, step)]
    tiles = f(np.stack([x[i:i + size, j:j + size] for i, j in corners]))
    total, weight = np.zeros(x.shape), np.zeros(x.shape)
    for (i, j), t in zip(corners, tiles):
        total[i:i + size, j:j + size] += w * t
        weight[i:i + size, j:j + size] += w
    return total / weight
