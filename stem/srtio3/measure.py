"""How much of each defect does a restorer keep?

    python -m srtio3.measure input gaussian sfin_published sfin_defects ...      -> results/srtio3/<model>.csv

Each image O is compared with the clean image C and with the perfect crystal P (same scene without defects):
    1. outside the defects, O = a + b P gives the contrast b of the image;
    2. in a disk of 3 angstrom around each column, O - b P = a + c D, where D is the change made by the defect: the
       Gaussian of the column, its two derivatives for a displacement, C - P for a hole.
P and D are blurred as much as O; this blur is fitted on ten images, outside the defects.

kept      sum(c) / sum(b) of the defects, minus the same ratio of the normal columns, relative to the clean image:
          1 = as strong as in the truth, 0 = rendered as a normal column
missed    share of the defects whose c / b stays below the 95th percentile of the normal columns
redrawn   hole: contrast of the crystal inside the hole, relative to its surroundings (0 = empty)
_lo, _hi  95 % interval, bootstrap over the images

"input" is the noisy image itself: what the data show before any restoration.
"""
import sys
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import gaussian_filter

from paths import DATA, RESULTS
from srtio3.scenes import CASES, COLUMNS, PIXEL, TEST_DWELLS, crystal

RADIUS = 3.0 / PIXEL
BLURS = np.arange(0, 4.01, 0.25)      # pixels
HEADER = "model,case,dwell,blur_px,r2,psnr,n_defects," + ",".join(k + e for k in ("kept", "missed", "redrawn") for e in ("", "_lo", "_hi"))


def outside_defects(C, P):
    m = gaussian_filter((np.abs(C - P) > 0.005).astype(float), RADIUS / 2) < 1e-3
    m[:16], m[-16:], m[:, :16], m[:, -16:] = False, False, False, False
    return m


def fit(values, *templates):
    """Coefficients c of values = a + c1 template1 + c2 template2 ..."""
    return np.linalg.lstsq(np.stack([np.ones(len(values)), *templates], axis=1), values, rcond=None)[0][1:]


def disk(y, x, r, size=256):
    Y, X = np.mgrid[int(y - r):int(y + r) + 2, int(x - r):int(x + r) + 2].reshape(2, -1)
    m = ((Y - y) ** 2 + (X - x) ** 2 <= r * r) & (np.minimum(Y, X) >= 0) & (np.maximum(Y, X) < size)
    return Y[m], X[m]


def fit_blur(images, cleans, perfects):
    """Blur of the clean image that best explains the images, and the share r2 of their variance explained that way."""
    best = []
    for O, C, P in zip(images, cleans, perfects):
        m = outside_defects(C, P)
        r2 = [np.corrcoef(gaussian_filter(C, s)[m], O[m])[0, 1] ** 2 for s in BLURS]
        best.append((BLURS[np.argmax(r2)], max(r2)))
    return np.median(best, axis=0)


def read(O, C, P, sites, shifts, hole, blur, case):
    """One row per column of the type under test: is it a defect, score, c, b (hole: contrast inside, contrast around)."""
    test, m = CASES[case], outside_defects(C, P)
    C, P = gaussian_filter(C, blur), gaussian_filter(P, blur)
    b = fit(O[m], P[m])[0]
    residual = O - b * P

    if test["kind"] == "hole":
        y, x, r = hole
        window = disk(y, x, r + RADIUS)
        c = fit(residual[window], (C - P)[window])[0]
        d = (np.hypot(*(np.mgrid[:256, :256] - hole[:2, None, None])) - r) * PIXEL
        inside, around = [fit(O[z], P[z])[0] for z in (d < -1.5, (d > 1.5) & (d < 4.5))]
        return [(1, c / b, c, b, inside, around)]

    crystal_ = crystal(test.get("sample", "thick"))
    column = "Ti" if test["column"] == "free" else test["column"]
    sigma = crystal_["columns"][column][3] / PIXEL
    amplitude = crystal_["amplitude"][column] / np.ptp(crystal_["cell"]) * sigma ** 2 / (sigma ** 2 + blur ** 2)
    sigma = np.hypot(sigma, blur)
    defects, rows = sites[sites[:, 3] > 0, :2], []
    for (y, x, k, kind, _), shift in zip(sites, shifts):
        if k != COLUMNS.index(test["column"]) or not (12 < y < 243 and 12 < x < 243):
            continue
        if kind == 0 and len(defects) and np.hypot(*(defects - [y, x]).T).min() * PIXEL <= 6:
            continue
        Y, X = disk(y, x, RADIUS)
        g = amplitude * np.exp(-((Y - y) ** 2 + (X - x) ** 2) / (2 * sigma ** 2))
        if test["kind"] == "displacement":
            c = fit(residual[Y, X], g * (Y - y) / sigma ** 2, g * (X - x) / sigma ** 2)      # displacement x b
            rows.append((kind > 0, np.hypot(*c) / b, c @ shift / (shift @ shift) if kind else 0, b, 0, 0))
        else:
            c = fit(residual[Y, X], g)[0]
            sign = -1 if "vacancy" in test["kind"] else 1
            rows.append((kind > 0, sign * c / b, c, b, 0, 0))
    return rows


def statistics(rows, truth):
    """kept, missed, redrawn."""
    defect = rows[:, 0] == 1

    def strength(r):
        return sum(sign * r[m, 2].sum() / r[m, 3].sum() for sign, m in ((1, defect), (-1, ~defect)) if m.any())

    normal = rows[~defect, 1]
    missed = np.mean(~(rows[defect, 1] > np.percentile(normal, 95))) if len(normal) else np.nan
    redrawn = np.nan if len(normal) else rows[:, 4].sum() / rows[:, 5].sum()
    return strength(rows) / strength(truth), missed, redrawn


def measure(args):
    model, case = args
    z = np.load(DATA / "srtio3" / "test" / f"{case}.npz")
    C, P = z["clean"].astype(float), z["perfect"].astype(float)
    outputs = z["noisy"] if model == "input" else np.load(DATA / "srtio3" / "restored" / model / f"{case}.npy", mmap_mode="r")
    scenes = [(C[i], P[i], z["sites"][z["image"] == i], z["shifts"][z["image"] == i], z["holes"][i]) for i in range(len(C))]
    truth = [read(s[0], *s, 0, case) for s in scenes]
    first = np.cumsum([0] + [len(t) for t in truth])                       # rows of image i: first[i] to first[i + 1]
    truth = np.array([row for t in truth for row in t], dtype=float)
    lines = []
    for j, dwell in enumerate(TEST_DWELLS):
        O = np.asarray(outputs[j], dtype=float)
        blur, r2 = fit_blur(O[:10], C[:10], P[:10])
        rows = np.array([row for o, s in zip(O, scenes) for row in read(o, *s, blur, case)], dtype=float)
        values, draws, rng = statistics(rows, truth), [], np.random.default_rng(0)
        for _ in range(1000):
            i = np.concatenate([np.arange(first[k], first[k + 1]) for k in rng.integers(0, len(O), len(O))])
            draws.append(statistics(rows[i], truth[i]))
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        psnr = np.mean(10 * np.log10(255 ** 2 / ((O - z["brightness"][j][:, None, None] * C) ** 2).mean((1, 2))))
        lines.append(f"{model},{case},{dwell},{blur},{r2:.4f},{psnr:.2f},{int(rows[:, 0].sum())},"
                     + ",".join(f"{x:.4f}" for k in range(3) for x in (values[k], lo[k], hi[k])))
    return lines


def main():
    models = sys.argv[1:]
    with Pool(12) as pool:
        lines = pool.map(measure, [(m, c) for m in models for c in CASES], chunksize=1)
    (RESULTS / "srtio3").mkdir(parents=True, exist_ok=True)
    for m in models:
        rows = [line for block in lines for line in block if line.startswith(m + ",")]
        (RESULTS / "srtio3" / f"{m}.csv").write_text("\n".join([HEADER, *rows]) + "\n")
        print("\n".join(rows))


if __name__ == "__main__":
    main()
