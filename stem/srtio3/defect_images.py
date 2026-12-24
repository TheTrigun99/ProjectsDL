"""Multislice images of SrTiO3 [110] with atoms removed, with the settings of the unit cell of external/SrTiO3_ADF.

    python -m srtio3.defect_images thick     a whole Sr-O or Ti column removed from a 364 A crystal: prints scenes.REMOVAL
    python -m srtio3.defect_images thin      one Sr or Ti atom out of ten removed, at each depth of a 55 A crystal
                                             -> data/srtio3/thin_cell.npz

Images with and without the defect share the same thermal displacements: their difference is the defect alone.
"""
import sys

import abtem
import numpy as np
from scipy.ndimage import gaussian_filter

from multislice import potential, scan
from paths import DATA
from srtio3.scenes import CACHE, LX, LY, SOURCE_SIGMA, fit_columns, source_blur
from simulate_clean import A_LAT, REPEAT, SETTINGS, orthogonal_cell

SLICE = A_LAT * 2 ** 0.5 / 4                                 # angstrom
NX, NY = 2 * SETTINGS["scan_points"][0], 2 * SETTINGS["scan_points"][1]


def frozen_crystal(cells):
    """Crystal of `cells` unit cells along the beam, and its thermal displacements."""
    atoms = orthogonal_cell() * (REPEAT[0], REPEAT[1], cells)
    sigma = SETTINGS["sigma_thermal_ang"] / np.sqrt(3)       # per axis
    rng = np.random.default_rng(1)
    return atoms, [rng.normal(0, sigma, atoms.positions.shape) for _ in range(SETTINGS["phonons"])]


def central_column(atoms, symbol):
    """Position (x, y) of the column of `symbol` closest to the centre, and its atoms sorted by depth."""
    xy, z = atoms.positions[:, :2], atoms.positions[:, 2]
    candidates = np.flatnonzero(atoms.symbols == symbol)
    centre = atoms.cell.lengths()[:2] / 2
    position = xy[candidates[np.argmin(np.hypot(*(xy[candidates] - centre).T))]]
    members = np.flatnonzero(np.hypot(*(xy - position).T) < 0.3)
    return position, members[np.argsort(z[members])]


def image(atoms, displacements, centre, removed=()):
    """Frozen-phonon image (y, x) of 2 x 2 projected cells around `centre`."""
    x, y = centre[0] - LX + np.arange(NX) * 2 * LX / NX, centre[1] - LY + np.arange(NY) * 2 * LY / NY
    positions = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    gpts = abtem.Potential(atoms, sampling=SETTINGS["sampling_ang"]).gpts
    keep, total = np.setdiff1d(np.arange(len(atoms)), removed), 0
    for d in displacements:
        moved = atoms[keep]
        moved.positions += d[keep]
        total = total + scan(*potential(moved, gpts, SLICE), SETTINGS["energy_ev"], SETTINGS["semiangle_mrad"],
                             SETTINGS["detector_mrad"], positions)
    return (total / len(displacements)).reshape(NX, NY).T


def thick():
    """Image of a removed column, projected on the Gaussian of this column in the perfect crystal."""
    atoms, displacements = frozen_crystal(REPEAT[2])
    columns = fit_columns(source_blur(np.load(CACHE)["image"]))
    Y, X = np.meshgrid((np.arange(NY) / NY - 0.5) * 2 * LY, (np.arange(NX) / NX - 0.5) * 2 * LX, indexing="ij")
    for name, symbol in (("SrO", "Sr"), ("Ti", "Ti")):
        position, members = central_column(atoms, symbol)
        loss = image(atoms, displacements, position) - image(atoms, displacements, position, members)
        loss = gaussian_filter(loss, (SOURCE_SIGMA * NY / (2 * LY), SOURCE_SIGMA * NX / (2 * LX)), mode="wrap")
        amplitude, sigma = columns[name][2:]
        g = amplitude * np.exp(-(Y ** 2 + X ** 2) / (2 * sigma ** 2))
        print(name, "%.3f" % ((loss * g).sum() / (g ** 2).sum()), flush=True)


def symmetrize(a):
    """Average with the mirror images in x and y, two symmetries of the crystal."""
    def flip(a, axis):
        return np.roll(np.flip(a, axis), 1, axis)
    a = (a + flip(a, -1)) / 2
    return (a + flip(a, -2)) / 2


def thin():
    (DATA / "srtio3").mkdir(parents=True, exist_ok=True)
    atoms, displacements = frozen_crystal(10)
    atoms.positions[:, 2] += SLICE / 2                       # atoms in the middle of the slices
    out = {}
    for name, symbol in (("SrO", "Sr"), ("Ti", "Ti")):
        position, members = central_column(atoms, symbol)
        perfect = image(atoms, displacements, position)
        if name == "SrO":                                    # 2 x 2 cells, the first pixel on a Sr-O column
            out["cell"] = symmetrize(perfect.reshape(2, NY // 2, 2, NX // 2).mean((0, 2)))
        members = members[atoms.symbols[members] == symbol]
        out["loss_" + name] = symmetrize(np.stack([image(atoms, displacements, position, [i]) - perfect for i in members]))
        print(name, "done", flush=True)
    np.savez(DATA / "srtio3" / "thin_cell.npz", **out)


if __name__ == "__main__":
    {"thick": thick, "thin": thin}[sys.argv[1]]()
