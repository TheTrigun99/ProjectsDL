"""Simulated HAADF images of SrTiO3 [110] with point defects.

    perfect crystal   multislice unit cell blurred by the source size, random rotation and offset
    defects           one Gaussian per atomic column, amplitude and width fitted on the multislice cell
    noise             calibrated model: smooth background, scan noise, Tukey-lambda noise in each pixel

    s = scene(rng)                                  s["clean"]: 0 and 1 = range of the perfect crystal
    noisy, b = add_noise(s["clean"], 1.6, rng)      dwell time in microseconds; b * s["clean"] is the target

The unit cell and the noise model are read from external/SrTiO3_ADF.
"""
import sys
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares

from paths import DATA, EXTERNAL

sys.path.append(str(EXTERNAL / "SrTiO3_ADF"))
from noise_model import apply_noise, load_params, sample_parameters, setting  # noqa: E402
from simulate_clean import CACHE, LX, LY, SOURCE_SIGMA  # noqa: E402

NOISE = load_params()
PIXEL = NOISE["px_ang"]                                      # angstrom
TRAIN_DWELLS = [64, 32, 16, 8, 4, 2, 1.6, 0.8, 0.4, 0.16]    # microseconds; the noise is extrapolated below 1.6
TEST_DWELLS = [16, 4, 1.6, 0.8, 0.4, 0.16]

COLUMNS = ["SrO", "Ti", "free"]                              # free: empty site of the projected cell
KINDS = ["none", "vacancy", "substitution", "displacement", "interstitial", "atom_vacancy"]

# Training laws: fraction of the columns with each defect, drawn between these bounds for every image.
LAWS = {
    "perfect": {},
    "defects": {"vacancy": (0, 0.06), "substitution": (0, 0.04), "displacement": (0, 0.06)},
}
# Test cases: a single defect, on 5 % of the columns. value = fraction of the column left, brightness factor,
# displacement or radius (angstrom). The last four are never seen in training.
CASES = {
    "empty_SrO": dict(kind="vacancy", column="SrO", value=0.0),
    "half_SrO": dict(kind="vacancy", column="SrO", value=0.5),
    "empty_Ti": dict(kind="vacancy", column="Ti", value=0.0),
    "bright_SrO": dict(kind="substitution", column="SrO", value=1.4),
    "shifted_Ti": dict(kind="displacement", column="Ti", value=0.3),
    "extra_column": dict(kind="interstitial", column="free", value=1.0),
    "hole": dict(kind="hole", column=None, value=4.0),
    "thin_Sr_vacancy": dict(kind="atom_vacancy", column="SrO", value=0, sample="thin"),
    "thin_Ti_vacancy": dict(kind="atom_vacancy", column="Ti", value=0, sample="thin"),
}
TEST_RATE = 0.05

# Multislice: removing a column subtracts its fitted Gaussian times this factor (python -m srtio3.defect_images thick).
REMOVAL = {"SrO": 1.288, "Ti": 1.272}


def source_blur(cell):
    ny, nx = cell.shape
    return gaussian_filter(cell, (SOURCE_SIGMA / (LY / ny), SOURCE_SIGMA / (LX / nx)), mode="wrap")


def fit_columns(cell):
    """Fits a constant and one Gaussian per column of the blurred cell. Returns {column: (y, x, amplitude, sigma)}."""
    ny, nx = cell.shape
    Y, X = np.meshgrid(np.arange(ny) * LY / ny, np.arange(nx) * LX / nx, indexing="ij")
    start = {"SrO": (0.0, 0.0), "Ti": (LY / 2, 0.0), "O": (LY / 2, LX / 2)}

    def model(p):
        out = p[0] + 0 * Y
        for (y0, x0), (dy, dx, a, s) in zip(start.values(), p[1:].reshape(3, 4)):
            for i in range(-2, 3):
                for j in range(-2, 3):
                    out = out + a * np.exp(-((Y - y0 - dy - i * LY) ** 2 + (X - x0 - dx - j * LX) ** 2) / (2 * s * s))
        return out

    p = least_squares(lambda p: (model(p) - cell).ravel(), [0.03] + [0, 0, 0.1, 0.5] * 3).x[1:].reshape(3, 4)
    return {name: (y0 + dy, x0 + dx, a, abs(s)) for (name, (y0, x0)), (dy, dx, a, s) in zip(start.items(), p)}


@lru_cache(maxsize=None)
def crystal(sample="thick"):
    """thick: 364 A, defects are whole columns. thin: 55 A, ten atoms per column; loss[column][depth] is the image change
    when one atom is missing, on 2 x 2 cells centred on the column (python -m srtio3.defect_images thin)."""
    if sample == "thick":
        cell = source_blur(np.load(CACHE)["image"])
        columns = fit_columns(cell)
        return dict(cell=cell, columns=columns, amplitude={c: columns[c][2] * REMOVAL[c] for c in REMOVAL})
    z = np.load(DATA / "srtio3" / "thin_cell.npz")
    cell = source_blur(z["cell"])
    columns = fit_columns(cell)
    ny, nx = cell.shape
    blur = (0, SOURCE_SIGMA / (LY / ny), SOURCE_SIGMA / (LX / nx))
    return dict(cell=cell, columns=columns, amplitude={c: columns[c][2] for c in REMOVAL},
                loss={c: gaussian_filter(z["loss_" + c], blur, mode="constant") for c in REMOVAL})


def gaussian(Y, X, y, x, s):
    return np.exp(-((Y - y) ** 2 + (X - x) ** 2) / (2 * s * s))


def training_defects(rng, sites, law):
    """At most one defect per SrO or Ti column."""
    rates = {kind: rng.uniform(*bounds) for kind, bounds in LAWS[law].items()}
    for i in np.flatnonzero(sites[:, 2] < 2):
        u = rng.uniform()
        for kind, rate in rates.items():
            if u < rate:
                value = {"vacancy": rng.uniform(0, 0.7), "substitution": rng.uniform(1.2, 1.7),
                         "displacement": rng.uniform(0.1, 0.4)}[kind]
                sites[i, 3:5] = KINDS.index(kind), value
                break
            u -= rate


def test_defects(rng, sites, test, size, depths):
    """The defect of the test case on 5 % of its columns, at least 6 angstrom apart."""
    inside = np.flatnonzero((sites[:, 2] == COLUMNS.index(test["column"]))
                            & np.all((sites[:, :2] > 12) & (sites[:, :2] < size - 13), axis=1))
    n, chosen = max(1, rng.binomial(len(inside), TEST_RATE)), []
    for i in rng.permutation(inside):
        if all(np.hypot(*(sites[i, :2] - sites[j, :2])) * PIXEL > 6 for j in chosen):
            chosen.append(i)
        if len(chosen) == n:
            break
    sites[chosen, 3:5] = KINDS.index(test["kind"]), test["value"]
    if test["kind"] == "atom_vacancy":
        sites[chosen, 4] = rng.integers(0, depths, len(chosen))


def scene(rng, law="defects", case=None, size=256):
    """Image of a crystal with the defects of a training law, or of a test case. Returns
    clean, perfect   with and without the defects, 0 and 1 = range of the perfect crystal
    sites            y, x (pixels), column, kind of defect, value
    shifts           displacement of each site (pixels)
    hole             y, x, radius (pixels), nan without hole"""
    test = CASES[case] if case else {}
    C = crystal(test.get("sample", "thick"))
    angle = np.radians(rng.uniform(0, 360))
    cos, sin = np.cos(angle), np.sin(angle)

    def crystal_axes(dy, dx):                                # pixels -> angstrom
        return (dy * cos - dx * sin) * PIXEL, (dy * sin + dx * cos) * PIXEL

    # perfect crystal; (oy, ox) is its origin in the image
    margin = int(np.ceil(np.hypot(LX, LY) / PIXEL)) + 1
    oy, ox = size / 2 + margin - rng.integers(0, 2 * margin + 1, 2)
    Y, X = np.mgrid[:size, :size].astype(float)
    ny, nx = C["cell"].shape
    yc, xc = crystal_axes(Y - oy, X - ox)
    perfect = map_coordinates(C["cell"], [yc / LY * ny, xc / LX * nx], order=3, mode="grid-wrap")

    n = int(np.ceil(size * PIXEL * 1.5 / LX)) + 2
    i, j = (a.ravel() for a in np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij"))
    sites = []
    for k, (y0, x0) in enumerate([C["columns"]["SrO"][:2], C["columns"]["Ti"][:2], (0.0, LX / 2)]):
        yc, xc = i * LY + y0, j * LX + x0
        y, x = (yc * cos + xc * sin) / PIXEL + oy, (-yc * sin + xc * cos) / PIXEL + ox
        sites += [[a, b, k, 0, 1] for a, b in zip(y, x) if 3 < a < size - 4 and 3 < b < size - 4]
    sites = np.array(sites, dtype=float)

    if case is None:
        training_defects(rng, sites, law)
    elif test["kind"] != "hole":
        test_defects(rng, sites, test, size, len(C["loss"][test["column"]]) if "loss" in C else 0)

    clean, shifts, hole = perfect.copy(), np.zeros((len(sites), 2)), np.full(3, np.nan)
    for i in np.flatnonzero(sites[:, 3]):
        y, x, column, kind, value = sites[i]
        column, kind = COLUMNS[int(column)], KINDS[int(kind)]
        column = "Ti" if column == "free" else column        # an extra column is a Ti column
        a, s = C["amplitude"][column], C["columns"][column][3] / PIXEL
        g = a * gaussian(Y, X, y, x, s)
        if kind in ("vacancy", "substitution"):
            clean += (value - 1) * g
        elif kind == "interstitial":
            clean += value * g
        elif kind == "displacement":
            phi = rng.uniform(0, 2 * np.pi)
            shifts[i] = value * np.sin(phi) / PIXEL, value * np.cos(phi) / PIXEL
            clean += a * gaussian(Y, X, y + shifts[i, 0], x + shifts[i, 1], s) - g
        else:                                                # one atom missing at depth `value`
            loss = C["loss"][column][int(value)]
            yc, xc = crystal_axes(Y - y, X - x)
            clean += map_coordinates(loss, [(yc / (2 * LY) + 0.5) * loss.shape[0], (xc / (2 * LX) + 0.5) * loss.shape[1]],
                                     order=3, mode="constant")
    if test.get("kind") == "hole":                           # no signal inside, edge smoothed over about 1 angstrom
        hole[:2], hole[2] = rng.uniform(0.35, 0.65, 2) * size, test["value"] / PIXEL
        inside = hole[2] - np.hypot(Y - hole[0], X - hole[1])
        clean *= 1 - 1 / (1 + np.exp(-inside * PIXEL / 0.25))

    low, high = C["cell"].min(), C["cell"].max()
    return dict(clean=(clean - low) / (high - low), perfect=(perfect - low) / (high - low), sites=sites, shifts=shifts, hole=hole)


def add_noise(clean, dwell, rng):
    """Noisy image, and the brightness b of the crystal: the clean target is b * clean."""
    p = sample_parameters(setting(NOISE, dwell), rng)
    # apply_noise stretches each image between its own minimum and maximum: undone here, or a defect would change the
    # brightness of the whole crystal
    q = {**p, "b_atom": p["b_atom"] * np.ptp(clean)}
    for bound in ("b_background_min", "b_background_max"):
        q[bound] += p["b_atom"] * clean.min()
    return apply_noise(clean, q, NOISE["scan_period_px"], rng)["noisy"], p["b_atom"]
