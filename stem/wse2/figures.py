"""CUDA_VISIBLE_DEVICES=0 python -m wse2.figures      -> figures/wse2_vacancies.png, wse2_contraction.png"""
import csv
import json

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from paths import RESULTS
from plots import BLUE, GREY, INK, ORANGE, image_grid, plt, save
from wse2.contraction import read, select
from wse2.images import PIXEL, restorer
from wse2.lattice import contrast, disk_mean, sites, vacancy_probability

MODELS = {"gaussian": "Gaussian filter", "tkrem_published": "tk_r_em, published", "sfin_published": "SFIN, published",
          "sffn_published": "SFFN, published", "atomsegnet_published": "AtomSegNet, published",
          "unet_perfect": "U-Net, perfect crystals", "sfin_perfect": "SFIN, perfect crystals",
          "unet_defects": "U-Net, with defects", "sfin_defects": "SFIN, with defects", "sffn_defects": "SFFN, with defects",
          "scgn_defects": "SCGN, with defects"}


def example(data, half):
    """Raw tile and index of the isolated vacancy whose 12 neighbours are the most regular on the raw image."""
    T, found = read(data, "gaussian"), []
    probability = vacancy_probability(np.concatenate([t["contrast"] for t in T]))
    for k, t in enumerate(T):
        for i in select(t, probability, np.random.default_rng(0))[0]:
            if t["se"][i].min() >= half and t["se"][i].max() < 256 - half:
                neighbours = cKDTree(t["se"]).query(t["se"][i], 13)[1][1:]
                found.append((t["contrast"][neighbours].std(), k, i))
    _, k, i = min(found)
    return T[k]["raw"], i


def vacancies(half=34):
    models = {"tkrem_published": "tk_r_em\n(published)", "atomsegnet_published": "AtomSegNet\n(published)",
              "sffn_published": "SFFN\n(published)", "unet_perfect": "U-Net trained on\nperfect crystals",
              "unet_defects": "U-Net trained\nwith defects"}
    rows, notes = [], []
    for data in ("A", "B"):
        raw, i = example(data, half)
        se, hollow = sites(raw)
        y, x = np.round(se[i]).astype(int)
        row, note = [], []
        for image in [raw, *[restorer(m)(raw) for m in models]]:
            crop, black = image[y - half:y + half, x - half:x + half], np.median(disk_mean(image, hollow))
            row.append((crop - black) / (gaussian_filter(crop, 1).max() - black))      # black: hollow sites, white: W
            note.append(f"{contrast(image, se, hollow)[i]:.2f}".replace("-", "−"))
        rows.append(row)
        notes.append(note)
    save(image_grid(rows, ["raw image", *models.values()], ["session A", "session B"], [[(half, half)]] * 2, 1.4 / PIXEL, notes),
         "wse2_vacancies.png")


def contraction():
    r = {(m, d): json.loads((RESULTS / "wse2" / f"{m}_{d}.json").read_text()) for m in MODELS for d in "AB"}
    with open(RESULTS / "wse2" / "noise.csv") as f:
        noise = {(row["model"], row["data"]): 100 * float(row["left"]) for row in csv.DictReader(f)}
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.6), layout="constrained", sharey=True, width_ratios=(3, 2, 2))
    fig.get_layout_engine().set(wspace=0.05)
    for data, color, dy in (("A", BLUE, -0.16), ("B", ORANGE, 0.16)):
        y = np.arange(len(MODELS)) + dy
        kept, low, high = np.array([[100 * v for v in (r[m, data]["kept"], *r[m, data]["kept_95"])] for m in MODELS]).T
        contrasts, left = [r[m, data]["contrast_restored"] for m in MODELS], [noise[m, data] for m in MODELS]
        for ax, x in zip(axes, (kept, contrasts, left)):
            ax.plot(x, y, "o", color=color, mec="white", mew=1.5, ms=11, clip_on=False, label=f"session {data}")
        axes[0].hlines(y, low, high, color=color, lw=2)
        axes[1].axvline(r["gaussian", data]["contrast_raw"], color=color, lw=1, zorder=1)
    axes[0].axvline(100, color=INK, lw=1, zorder=1)
    axes[0].set(xlabel="kept contraction (%)", xlim=(0, 140), yticks=range(len(MODELS)), yticklabels=MODELS.values(),
                ylim=(len(MODELS) - 0.5, -0.5))
    axes[1].set(xlabel="contrast of the vacancies", xlim=(-0.4, 1.1))
    axes[2].set(xlabel="noise left (%)", xlim=(0, 100))
    for ax in axes:
        ax.tick_params(length=0)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.grid(axis="x")
        ax.spines[:].set_visible(False)
        for y in (0.5, 4.5, 6.5):
            ax.axhline(y, color=GREY, lw=0.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=2, handletextpad=0.1)
    save(fig, "wse2_contraction.png")


if __name__ == "__main__":
    contraction()
    vacancies()
