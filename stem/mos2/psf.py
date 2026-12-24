"""HAADF images of isolated MoS2 columns (one Mo, one S, two S) by multislice.

    python -m mos2.psf            -> data/mos2/psf.npz
    python -m mos2.psf check      compares the multislice image of a monolayer with the sum of its column images
"""
import sys

import abtem
import numpy as np
from ase import Atoms
from ase.build import mx2

from paths import DATA

ENERGY, SEMIANGLE, DETECTOR = 80e3, 25, (60, 200)            # eV, mrad, mrad
PIXEL = 0.2                                                  # angstrom
HALF = 16                                                    # column images of 33 x 33 pixels
PATH = DATA / "mos2" / "psf.npz"

abtem.config.set({"device": "cpu", "fft": "fftw"})


def image(atoms, start, end, gpts):
    potential = abtem.Potential(atoms, gpts=gpts, slice_thickness=0.5, projection="infinite")
    pixels = [round((b - a) / PIXEL) for a, b in zip(start, end)]
    grid = abtem.GridScan(start=start, end=end, gpts=pixels, endpoint=False)
    probe = abtem.Probe(energy=ENERGY, semiangle_cutoff=SEMIANGLE)
    return probe.scan(potential, scan=grid, detectors=abtem.AnnularDetector(*DETECTOR)).compute().array.astype(float)


def main():
    out, c = {}, 6.0
    for name, z in (("Mo", [4.0]), ("S", [4.0]), ("S2", [4.0 - 1.56, 4.0 + 1.56])):
        atoms = Atoms(name, positions=[(c, c, h) for h in z], cell=(2 * c, 2 * c, 8.0))
        a = image(atoms, (c - HALF * PIXEL,) * 2, (c + (HALF + 1) * PIXEL,) * 2, (300, 300))
        out[name] = a - np.median(a[[0, -1]])                # vacuum level
    PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(PATH, **out)


def check():
    """6 x 4 cells with 3 Mo vacancies, 4 single and 1 double S vacancies; the pixels and the atoms share a grid."""
    rng = np.random.default_rng(1)
    atoms = abtem.orthogonalize_cell(mx2("MoS2", a=3.16, thickness=3.12, vacuum=4.0)) * (6, 4, 1)
    pairs = {}
    for i in np.flatnonzero(atoms.symbols == "S"):
        pairs.setdefault(tuple(np.round(atoms.positions[i, :2], 2)), []).append(i)
    pairs = list(pairs.values())
    rng.shuffle(pairs)
    removed = [*rng.choice(np.flatnonzero(atoms.symbols == "Mo"), 3, replace=False), *[p[0] for p in pairs[:4]], *pairs[4]]
    del atoms[sorted(removed)]
    cell = atoms.cell.lengths()[:2]
    full = image(atoms, (0, 0), cell, (480, 552))
    full -= full.min()

    columns, psf = {}, np.load(PATH)
    for symbol, position in zip(atoms.symbols, np.round(atoms.positions[:, :2], 2)):
        key = tuple(position)
        columns[key] = "S2" if key in columns else symbol
    kx, ky = np.fft.fftfreq(full.shape[0])[:, None], np.fft.fftfreq(full.shape[1])[None]
    total = 0
    for position, name in columns.items():
        g = np.zeros(full.shape)
        g[:2 * HALF + 1, :2 * HALF + 1] = psf[name]
        x, y = np.array(position) / cell * full.shape - HALF
        total = total + np.fft.fft2(g) * np.exp(-2j * np.pi * (kx * x + ky * y))
    total = np.fft.ifft2(total).real
    total -= total.min()

    print("pixel correlation %.4f" % np.corrcoef(full.ravel(), total.ravel())[0, 1])
    X, Y = np.meshgrid(*[np.arange(n) * L / n for n, L in zip(full.shape, cell)], indexing="ij")
    for name in ("Mo", "S", "S2"):
        disks = [np.hypot(X - x, Y - y) < 0.6 for (x, y), n in columns.items() if n == name]
        print(name, "multislice / sum of columns, within 0.6 A: %.3f" % np.mean([full[d].sum() / total[d].sum() for d in disks]))


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
