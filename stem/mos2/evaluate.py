"""Reads every column of the test images on the counts, on the L1 restoration and on 8 diffusion samples.

    CUDA_VISIBLE_DEVICES=0 python -m mos2.evaluate      -> data/mos2/readings.npz (one row per image, dose and column)
"""
import math

import numpy as np
import torch

from mos2.columns import closest, log_likelihoods, windows
from mos2.simulate import COUNTS, SIZE, expose
from mos2.train import condition
from paths import DATA
from unet import UNet

DOSES = [200, 500, 1000, 2000, 5000, 10000, 20000]           # e-/A^2
SAMPLES, STEPS = 8, 50


def load(name, channels):
    net = UNet(channels, time=name == "diffusion").cuda().eval()
    net.load_state_dict(torch.load(DATA / "mos2" / f"{name}.pt", map_location="cuda"))
    return net


def sample(net, c, generator):
    """Ancestral sampling of the posterior, with the cosine schedule and v prediction."""
    c = c.expand(SAMPLES, -1, -1, -1)
    x = torch.randn(SAMPLES, 1, SIZE, SIZE, device="cuda", generator=generator)
    times = torch.linspace(1, 0, STEPS + 1).clamp(1e-4, 1 - 1e-4).tolist()
    for i, (t, s) in enumerate(zip(times[:-1], times[1:])):
        (a, b), (a_next, b_next) = [(math.cos(u * math.pi / 2), math.sin(u * math.pi / 2)) for u in (t, s)]
        v = net(torch.cat([x, c], 1), torch.full((SAMPLES,), 1000 * t, device="cuda")).float()
        x0, noise = a * x - b * v, b * x + a * v
        if i < STEPS - 1:
            variance = (b_next / b) ** 2 * (1 - (a / a_next) ** 2)
            x = (a_next * x0 + math.sqrt(b_next ** 2 - variance) * noise
                 + math.sqrt(variance) * torch.randn(x.shape, device="cuda", generator=generator))
    return (x0 / 2 + 0.5)[:, 0].cpu().numpy()


def main():
    test = np.load(DATA / "mos2" / "test.npz")
    l1, diffusion = load("l1", 2), load("diffusion", 3)
    generator = torch.Generator("cuda").manual_seed(0)
    rows = []
    for i, clean in enumerate(test["clean"]):
        truth = test["columns"][test["image"] == i]
        positions, species, atoms = truth[:, :2], truth[:, 2].astype(int), truth[:, 3].astype(int)
        columns = windows(positions, species, atoms, clean)
        index = [c for c, *_ in columns]
        for dose in DOSES:
            counts = expose(clean, dose, np.random.default_rng([i, dose]))
            c = condition(torch.from_numpy(counts).float().cuda()[None, None], torch.full((1, 1, 1, 1), math.log10(dose), device="cuda"))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                restored = l1(c).float()[0, 0].cpu().numpy()
                samples = sample(diffusion, c, generator)
            rows.append(np.column_stack([
                np.full(len(index), i), np.full(len(index), dose), species[index], atoms[index],
                log_likelihoods(columns, counts, dose), closest(columns, counts / (dose * COUNTS)), closest(columns, restored),
                *[closest(columns, s) for s in samples]]))
        print("image", i, flush=True)
    rows = np.concatenate(rows)
    np.savez(DATA / "mos2" / "readings.npz", image=rows[:, 0].astype(int), dose=rows[:, 1], species=rows[:, 2].astype(int),
             atoms=rows[:, 3].astype(int), log_likelihoods=rows[:, 4:7], counts=rows[:, 7].astype(int),
             l1=rows[:, 8].astype(int), diffusion=rows[:, 9:].astype(int))


if __name__ == "__main__":
    main()
