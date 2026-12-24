"""Does a restorer keep the contraction of the W lattice around the Se vacancies of WSe2?

    CUDA_VISIBLE_DEVICES=0 python -m wse2.contraction sfin_defects A      (or B, simulated)
    -> results/wse2/<model>_<data>.json

1. The contrast of every Se site is read on the raw image; a mixture model gives the sure vacancies and the sure full columns.
2. Windows are cut around isolated sites of both kinds, at the same places in the raw and in the restored images, aligned by
   cross-correlation and averaged.
3. A Gaussian is fitted on the three W around the site. contraction = change of the W-W distance around the vacancies, in %
   of the one around the full columns; kept = contraction of the restored images / contraction of the raw images.
4. 95 % intervals: bootstrap over the images, then over the windows of each image, with the same draws for raw and restored.

contrast = median contrast of these vacancies: 0 = hollow site, 1 = full Se column.
"""
import json
import sys

import numpy as np
from scipy.ndimage import fourier_shift, maximum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from skimage.registration import phase_cross_correlation

from paths import RESULTS
from wse2.images import PIXEL, restorer, tiles
from wse2.lattice import contrast, sites, vacancy_probability

HALF = 32                                                    # half window, pixels
KINDS = ("vacancy", "full")


def read(data, model):
    """One dictionary per tile: raw and restored tile, Se sites, their contrast in both."""
    f, out = restorer(model), []
    for name, raw in tiles(data):
        se, hollow = sites(raw)
        if len(se) < 50:
            continue
        restored = f(raw)
        out.append(dict(name=name, raw=raw, restored=restored, se=se, contrast=contrast(raw, se, hollow),
                        contrast_restored=contrast(restored, se, hollow)))
        if len(out) % 100 == 0:
            print(len(out), "tiles", flush=True)
    return out


def select(t, probability, rng):
    """Isolated sites of a tile: sure vacancies, and about two sure full columns for each."""
    r = t["contrast"]
    p, dark = probability(r), r < 0.75
    others = np.zeros(len(r))
    if dark.any():
        others = cKDTree(t["se"][dark]).query_ball_point(t["se"], 32, return_length=True) - dark
    vacancy = np.flatnonzero((p > 0.99) & (others == 0))
    full = np.flatnonzero((p < 0.001) & (np.abs(r - 1) < 0.1) & (others == 0))
    full = rng.choice(full, min(len(full), 2 * max(len(vacancy), 5)), replace=False)
    centre = np.round(t["se"])
    inside = np.all((centre >= HALF) & (centre < len(t["raw"]) - HALF), axis=1)
    return vacancy[inside[vacancy]], full[inside[full]]


def align(windows, reference):
    out = []
    for w in windows:
        shift = phase_cross_correlation(reference, w, upsample_factor=20, normalization=None)[0]
        out.append(np.fft.ifft2(fourier_shift(np.fft.fft2(w), shift)).real)
    return np.array(out)


def triangle(mean):
    """Pixels of the three W columns around the centre."""
    peaks = np.argwhere(mean == maximum_filter(mean, 5))
    peaks = peaks[np.all((peaks >= 3) & (peaks < 2 * HALF - 3), axis=1)]
    v = mean[tuple(peaks.T)] - mean.min()
    w = peaks[v > np.sqrt(np.percentile(v, 90) * np.percentile(v, 30))]
    return w[np.argsort(np.hypot(*(w - HALF).T))[:3]]


def side(mean, corners):
    """Mean W-W distance, in angstrom: a constant and a Gaussian fitted within 0.8 angstrom of each W."""
    Y, X = np.mgrid[:2 * HALF, :2 * HALF] * PIXEL
    w = []
    for y0, x0 in corners * PIXEL:
        m = np.hypot(Y - y0, X - x0) <= 0.8
        y, x, v = Y[m], X[m], mean[m]
        w.append(least_squares(
            lambda p: p[0] + p[1] * np.exp(-((y - p[2]) ** 2 + (x - p[3]) ** 2) / (2 * p[4] ** 2)) - v,
            [v.min(), np.ptp(v), y0, x0, 0.45], x_scale=[v.std(), v.std(), 0.1, 0.1, 0.1]).x[2:4])
    return np.mean([np.hypot(*(w[i] - w[j])) for i, j in ((0, 1), (1, 2), (0, 2))])


def bootstrap(image, n, draws=1000):
    """Weight of each window in each draw, for both kinds."""
    rng = np.random.default_rng(0)
    members = {k: [np.flatnonzero(image[k] == i) for i in range(n)] for k in ("full", "vacancy")}
    weight = {k: np.zeros((draws, len(image[k]))) for k in KINDS}
    for b in range(draws):
        drawn = rng.integers(0, n, n)
        for k in members:
            i = np.concatenate([rng.choice(members[k][d], len(members[k][d])) for d in drawn if len(members[k][d])])
            weight[k][b] = np.bincount(i, minlength=len(image[k])) / len(i)
    return weight


def main():
    model, data = sys.argv[1:]
    T = read(data, model)
    names = sorted({t["name"] for t in T})
    probability = vacancy_probability(np.concatenate([t["contrast"] for t in T]))

    rng = np.random.default_rng(0)
    windows = {(v, k): [] for v in ("raw", "restored") for k in KINDS}
    image, contrasts = {k: [] for k in KINDS}, {"raw": [], "restored": []}
    for t in T:
        chosen = dict(zip(KINDS, select(t, probability, rng)))
        for k in KINDS:
            image[k] += [names.index(t["name"])] * len(chosen[k])
            for y, x in np.round(t["se"][chosen[k]]).astype(int):
                for v in ("raw", "restored"):
                    windows[v, k].append(t[v][y - HALF:y + HALF, x - HALF:x + HALF])
        contrasts["raw"] += list(t["contrast"][chosen["vacancy"]])
        contrasts["restored"] += list(t["contrast_restored"][chosen["vacancy"]])
    image = {k: np.array(i) for k, i in image.items()}
    print(len(T), "tiles,", {k: len(i) for k, i in image.items()}, "windows", flush=True)

    weight, corners, contraction, draws = bootstrap(image, len(names)), None, {}, {}
    for v in ("raw", "restored"):
        full = align(windows[v, "full"], np.mean(windows[v, "full"], axis=0))
        full = align(windows[v, "full"], full.mean(0))
        vacancy = align(windows[v, "vacancy"], full.mean(0))
        if corners is None:                                  # same starting points for the raw and the restored images
            corners = triangle(full.mean(0))

        def measure(full, vacancy):
            return 100 * (side(vacancy, corners) / side(full, corners) - 1)

        contraction[v] = measure(full.mean(0), vacancy.mean(0))
        means = [(weight[k] @ a.reshape(len(a), -1)).reshape(-1, 2 * HALF, 2 * HALF) for k, a in (("full", full), ("vacancy", vacancy))]
        draws[v] = np.array([measure(*m) for m in zip(*means)])

    out = dict(model=model, data=data, images=len(names), vacancies=len(image["vacancy"]), full_columns=len(image["full"]))
    for name, value, d in (("contraction_raw", contraction["raw"], draws["raw"]),
                           ("contraction", contraction["restored"], draws["restored"]),
                           ("kept", contraction["restored"] / contraction["raw"], draws["restored"] / draws["raw"])):
        out[name], out[name + "_95"] = round(value, 4), np.percentile(d, [2.5, 97.5]).round(4).tolist()
    for v in ("raw", "restored"):
        out["contrast_" + v] = round(float(np.nanmedian(contrasts[v])), 4)
    (RESULTS / "wse2").mkdir(parents=True, exist_ok=True)
    (RESULTS / "wse2" / f"{model}_{data}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
