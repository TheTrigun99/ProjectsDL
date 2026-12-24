"""python -m srtio3.figures      -> figures/srtio3_defects.png, srtio3_unseen.png, srtio3_kept.png"""
import csv

import numpy as np

from paths import DATA, RESULTS
from plots import BLUE, GREY, INK, ORANGE, image_grid, plt, save
from srtio3.measure import outside_defects
from srtio3.scenes import PIXEL, TEST_DWELLS

SEEN = {"empty_SrO": "empty Sr-O column", "half_SrO": "half-empty Sr-O column", "bright_SrO": "Sr-O column 40 % brighter",
        "empty_Ti": "empty Ti column", "shifted_Ti": "Ti column shifted by 0.3 Å"}
UNSEEN = {"extra_column": "extra Ti column", "hole": "hole, 8 Å wide", "thin_Sr_vacancy": "1 Sr atom of 10 missing (16 µs)",
          "thin_Ti_vacancy": "1 Ti atom of 10 missing (16 µs)"}


def examples(name, cases, models, half, dwell=1.6):
    """One row per test case: input, truth and restored images around the first defect that is far enough from the border."""
    j, rows, circles = TEST_DWELLS.index(dwell), [], []
    for case in cases:
        z = np.load(DATA / "srtio3" / "test" / f"{case}.npz")
        if case == "hole":
            i, (y, x) = 0, np.round(z["holes"][0, :2]).astype(int)
        else:
            s = z["sites"]
            k = np.flatnonzero((s[:, 3] > 0) & np.all((s[:, :2] > half) & (s[:, :2] < 255 - half), axis=1))[0]
            i, (y, x) = z["image"][k], np.round(s[k, :2]).astype(int)
        clean, crop = z["clean"][i], np.s_[y - half:y + half, x - half:x + half]
        images = [z["noisy"][j, i], clean]
        images += [np.load(DATA / "srtio3" / "restored" / m / f"{case}.npy", mmap_mode="r")[j, i].astype(float) for m in models]
        m, row = outside_defects(clean, z["perfect"][i]), []
        for image in images:                                 # black and white: range of the truth, in the whole row
            slope, offset = np.polyfit(clean[m], image[m], 1)
            row.append(((image[crop] - offset) / slope - clean[crop].min()) / np.ptp(clean[crop]))
        rows.append(row)
        circles.append([] if case == "hole" else [(half, half)])
    save(image_grid(rows, [f"input, {dwell} µs", "truth", *models.values()], list(cases.values()), circles, 1.7 / PIXEL), name)


def kept():
    """Kept fraction (%) of each defect, for the networks trained here."""
    def read(model, case):
        with open(RESULTS / "srtio3" / f"{model}.csv") as f:
            dwell = 16 if case.startswith("thin") else 1.6
            return next(100 * float(r["kept"]) for r in csv.DictReader(f) if r["case"] == case and float(r["dwell"]) == dwell)

    names, networks = {**SEEN, **UNSEEN}, ["unet", "sfin", "sffn", "scgn"]
    fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")
    ax.grid(axis="x")
    for x in (0, 100):
        ax.axvline(x, color=INK, lw=1)
    for law, color, n, label in (("perfect", ORANGE, 2, "trained on perfect crystals (U-Net, SFIN)"),
                                 ("defects", BLUE, 4, "trained with defects (U-Net, SFIN, SFFN, SCGN)")):
        points = [(read(f"{network}_{law}", case), y + 0.14 * k - 0.21) for y, case in enumerate(names)
                  for k, network in enumerate(networks[:n])]
        ax.plot(*zip(*points), "o", color=color, mec="white", mew=1.5, ms=11, clip_on=False, label=label)
    ax.axhline(len(SEEN) - 0.5, color=GREY, lw=1)
    ax.text(230, len(SEEN) - 0.62, "in the training images", ha="right", color=GREY)
    ax.text(230, len(SEEN) - 0.38, "never in the training images", ha="right", va="top", color=GREY)
    ax.set(yticks=range(len(names)), yticklabels=names.values(), ylim=(len(names) - 0.5, -0.5), xlim=(-10, 230),
           xlabel="kept fraction of the defect (%): 0 = erased, 100 = as in the truth")
    ax.tick_params(length=0)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.spines[:].set_visible(False)
    fig.legend(loc="outside upper left", ncols=2, handletextpad=0.1)
    save(fig, "srtio3_kept.png")


if __name__ == "__main__":
    examples("srtio3_defects.png",
             {"empty_Ti": "empty\nTi column", "bright_SrO": "Sr-O column\n40 % brighter", "extra_column": "extra\nTi column"},
             {"unet_perfect": "U-Net trained on\nperfect crystals", "unet_defects": "U-Net trained\nwith defects",
              "sffn_published": "SFFN\n(published)", "atomsegnet_published": "AtomSegNet\n(published)"}, half=52)
    examples("srtio3_unseen.png", {"extra_column": "extra\nTi column", "hole": "hole,\n8 Å wide"},
             {"unet_defects": "U-Net", "sfin_defects": "SFIN", "sffn_defects": "SFFN", "scgn_defects": "SCGN"}, half=64)
    kept()
