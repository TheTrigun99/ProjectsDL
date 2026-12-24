"""CUDA_VISIBLE_DEVICES=0 python -m mos2.figures      -> figures/mos2_images.png, mos2_rates.png"""
import csv
import math

import numpy as np
import torch

from mos2.evaluate import DOSES, load, sample
from mos2.psf import PIXEL
from mos2.simulate import expose
from mos2.train import condition
from paths import DATA, RESULTS
from plots import BLUE, GREEN, GREY, INK, ORANGE, image_grid, plt, save

READERS = {"counts": ("raw counts", GREEN), "l1": ("U-Net (L1)", BLUE), "diffusion": ("diffusion, one sample", ORANGE)}


def images(doses=(1000, 10000), half=32):
    """Centre of the test image that has the most single S vacancies there (circles)."""
    test, crop = np.load(DATA / "mos2" / "test.npz"), np.s_[64 - half:64 + half, 64 - half:64 + half]
    y, x, species, atoms = test["columns"].T
    vacancy = (species == 1) & (atoms == 1) & (np.maximum(np.abs(y - 64), np.abs(x - 64)) < half - 5)
    i = np.bincount(test["image"][vacancy]).argmax()
    vacancy &= test["image"] == i
    clean, l1, diffusion = test["clean"][i], load("l1", 2), load("diffusion", 3)
    generator, rows = torch.Generator("cuda").manual_seed(0), []
    for dose in doses:
        counts = expose(clean, dose, np.random.default_rng([i, dose]))
        c = condition(torch.from_numpy(counts).float().cuda()[None, None], torch.full((1, 1, 1, 1), math.log10(dose), device="cuda"))
        with torch.no_grad():
            restored = [l1(c)[0, 0].cpu().numpy(), *sample(diffusion, c, generator)[:3]]
        rows.append([counts[crop] / np.percentile(counts, 99), *[image[crop] / 0.6 for image in (clean, *restored)]])
    circles = list(zip(y[vacancy] - 64 + half, x[vacancy] - 64 + half))
    save(image_grid(rows, ["counts", "truth", "U-Net (L1)", *[f"diffusion,\nsample {k}" for k in (1, 2, 3)]],
                    [f"{d:,} e⁻/Å²" for d in doses], [circles] * len(doses), 1.1 / PIXEL), "mos2_images.png")


def rates():
    with open(RESULTS / "mos2.csv") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, error, title in zip(axes, ("single S vacancy filled", "full S column emptied"),
                                ("Single S vacancies that are filled", "Full S columns that are emptied")):
        for reader, (label, color) in READERS.items():
            measured, ideal = [[100 * float(r[k]) for r in rows if r["error"] == error and r["reader"] == reader]
                               for k in ("rate", "ideal_training_prior")]
            ax.plot(DOSES, ideal, color=color)
            ax.plot(DOSES, measured, "o", color=color, mec="white", mew=1.5, ms=11, clip_on=False, label=label)
        ax.set(xscale="log", xlabel="dose (e⁻/Å²)", xticks=DOSES, xticklabels=[f"{d:,}" for d in DOSES], ylim=(0, None))
        ax.minorticks_off()
        ax.yaxis.set_major_formatter("{x:.0f} %")
        ax.tick_params(length=0, pad=12)
        ax.grid(axis="y")
        ax.spines["left"].set_visible(False)
        ax.set_title(title, loc="left", color=INK)
    handles = [*axes[0].get_legend_handles_labels()[0], plt.Line2D([], [], color=GREY, label="lines: ideal observer")]
    fig.legend(handles=handles, loc="outside upper left", ncols=4)
    save(fig, "mos2_rates.png")


if __name__ == "__main__":
    images()
    rates()
