"""Trains the L1 restorer or the diffusion model, on Poisson counts drawn on the fly (dose log-uniform in 1e2-1e5 e-/A^2).

    CUDA_VISIBLE_DEVICES=0 python -m mos2.train l1 --steps 30000
    CUDA_VISIBLE_DEVICES=0 python -m mos2.train diffusion --steps 60000      -> data/mos2/<model>.pt

Both see two channels: counts / (dose * COUNTS), in the units of the clean image, and the logarithm of the dose.
Diffusion: x0 = 2 clean - 1, cosine schedule, v prediction, exponential moving average of the weights.
"""
import argparse
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from mos2.simulate import COUNTS
from paths import DATA
from unet import UNet


def condition(counts, log_dose):
    """counts (n, 1, H, W), log_dose (n, 1, 1, 1)."""
    return torch.cat([(counts / (10 ** log_dose * COUNTS)).clamp(0, 64), (log_dose / 5).expand_as(counts)], 1)


def batch(images, n):
    x = images[torch.randint(len(images), (n,), device="cuda")][:, None]
    if torch.rand(()) < 0.5:
        x = x.flip(-1)
    if torch.rand(()) < 0.5:
        x = x.flip(-2)
    if torch.rand(()) < 0.5:
        x = x.transpose(-1, -2)
    log_dose = torch.empty(n, 1, 1, 1, device="cuda").uniform_(2, 5)
    return x, condition(torch.poisson(10 ** log_dose * COUNTS * x.clamp(min=0)), log_dose)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["l1", "diffusion"])
    ap.add_argument("--steps", type=int, default=30000)
    a = ap.parse_args()
    diffusion = a.model == "diffusion"

    torch.manual_seed(0)
    images = torch.from_numpy(np.load(DATA / "mos2" / "train.npy")).cuda()
    net = UNet(3 if diffusion else 2, time=diffusion).cuda()
    ema = copy.deepcopy(net).eval()
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda k: min(1, k / 1000) * 0.5 * (1 + math.cos(math.pi * k / a.steps)))
    total = 0.0
    for step in range(1, a.steps + 1):
        x, c = batch(images, 32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if diffusion:
                x0 = 2 * x - 1
                t = torch.rand(len(x), device="cuda").clamp(1e-4, 1 - 1e-4)
                alpha, sigma = (f(t * math.pi / 2)[:, None, None, None] for f in (torch.cos, torch.sin))
                noise = torch.randn_like(x0)
                v = net(torch.cat([alpha * x0 + sigma * noise, c], 1), 1000 * t).float()
                loss = F.mse_loss(v, alpha * noise - sigma * x0)
            else:
                loss = (net(c).float() - x).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for p, q in zip(ema.parameters(), net.parameters()):
                p.lerp_(q, 1e-3)
        total += loss.item()
        if step % 500 == 0:
            print(f"step {step}  loss {total / 500:.5f}", flush=True)
            total = 0.0
        if step % 5000 == 0 or step == a.steps:
            torch.save((ema if diffusion else net).state_dict(), DATA / "mos2" / f"{a.model}.pt")


if __name__ == "__main__":
    main()
