"""Trains one network on scenes drawn on the fly, with the recipe of SFIN, SFFN and SCGN: L1 loss, Adam, batches of 8.

    CUDA_VISIBLE_DEVICES=0 python -m srtio3.train sfin defects      -> data/srtio3/checkpoints/sfin_defects.pt

SCGN has its own schedule: constant learning rate, fewer steps.
"""
import argparse

import numpy as np
import torch

from networks import build
from paths import DATA
from srtio3.scenes import LAWS, TRAIN_DWELLS, add_noise, scene


class Scenes(torch.utils.data.Dataset):
    """Image i of a law is always the same, for every network."""

    def __init__(self, law, n):
        self.law, self.n = law, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng([list(LAWS).index(self.law), i])
        clean = scene(rng, law=self.law)["clean"]
        noisy, brightness = add_noise(clean, rng.choice(TRAIN_DWELLS), rng)
        return torch.from_numpy(noisy[None]).float(), torch.from_numpy(brightness * clean[None]).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("network", choices=["unet", "sfin", "sffn", "scgn"])
    ap.add_argument("law", choices=list(LAWS))
    ap.add_argument("--steps", type=int)
    a = ap.parse_args()
    scgn = a.network == "scgn"
    steps = a.steps or (12500 if scgn else 20000)
    batch, chunks = 8, 2 if scgn else 1                      # SCGN: two half batches, to fit in 24 GB

    torch.manual_seed(0)
    net = build(a.network).cuda().train()
    optimizer = torch.optim.Adam(net.parameters(), lr=2e-4)
    milestones = [] if scgn else [int(f * steps) for f in (0.5, 0.8, 0.85, 0.9, 0.95)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, 0.5)
    loader = torch.utils.data.DataLoader(Scenes(a.law, steps * batch), batch_size=batch, num_workers=6)
    path = DATA / "srtio3" / "checkpoints" / f"{a.network}_{a.law}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)

    total = 0.0
    for step, (noisy, clean) in enumerate(loader, start=1):
        optimizer.zero_grad()
        for x, y in zip(noisy.cuda().chunk(chunks), clean.cuda().chunk(chunks)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = (net(x).float() - y).abs().mean() / chunks
            loss.backward()
            total += loss.item()
        optimizer.step()
        scheduler.step()
        if step % 500 == 0 or step == steps:
            print(f"step {step}  loss {total / ((step - 1) % 500 + 1):.4f}", flush=True)
            total = 0.0
        if step % 2000 == 0 or step == steps:
            torch.save({"net": net.state_dict(), "step": step}, path)


if __name__ == "__main__":
    main()
