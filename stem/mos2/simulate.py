"""HAADF images of monolayer MoS2 with vacancies, at a given electron dose.

    clean image   sum of the column images of psf.py, placed at sub-pixel positions in Fourier space;
                  1 = peak of an isolated Mo column
    noisy image   Poisson counts of mean COUNTS * dose * clean (dose in e-/A^2)
    truth         positions of the columns, species (0 = Mo, 1 = S) and number of atoms (Mo: 0-1, S: 0-2)
"""
import numpy as np

from mos2.psf import PATH, PIXEL

A = 3.16                                                     # lattice parameter, angstrom
SIZE = 128                                                   # pixels
PAD = 32                                                     # extra border during rendering: no periodic wrapping
SOURCE = 0.3 / PIXEL                                         # source size (Gaussian sigma), pixels
psf = np.load(PATH)
IMAGES = {(0, 1): psf["Mo"], (1, 1): psf["S"], (1, 2): psf["S2"]}


def frequencies(n):
    return np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]


def spectra(n):
    """Fourier transform of each column image centred on the pixel (0, 0) of an n x n grid, with the source blur."""
    ky, kx = frequencies(n)
    out = {}
    for key, p in IMAGES.items():
        g = np.zeros((n, n))
        g[:len(p), :len(p)] = p
        g = np.roll(g, (-(len(p) // 2),) * 2, axis=(0, 1))
        out[key] = np.fft.rfft2(g) * np.exp(-2 * np.pi ** 2 * SOURCE ** 2 * (ky ** 2 + kx ** 2))
    return out


UNIT = np.fft.irfft2(spectra(SIZE)[0, 1]).max()
SPECTRA = {n: {key: s / UNIT for key, s in spectra(n).items()} for n in (SIZE, SIZE + 2 * PAD)}
COUNTS = PIXEL ** 2 * UNIT


def render(positions, species, atoms, size=SIZE, pad=PAD):
    n = size + 2 * pad
    ky, kx = frequencies(n)
    total = np.zeros((n, n // 2 + 1), complex)
    for key, spectrum in SPECTRA[n].items():
        y, x = positions[(species == key[0]) & (atoms == key[1])].T[..., None, None] + pad
        total += spectrum * np.exp(-2j * np.pi * (ky * y + kx * x)).sum(0)
    return np.fft.irfft2(total, s=(n, n))[pad:pad + size, pad:pad + size]


def lattice(rng):
    """Columns inside the field of view and 4 angstrom around, random rotation and origin."""
    angle = rng.uniform(0, 2 * np.pi / 3)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    a1, a2 = rotation @ [A, 0], rotation @ [A / 2, A * np.sqrt(3) / 2]
    origin = rng.uniform(0, 1, 2) @ np.stack([a1, a2])
    side = SIZE * PIXEL
    n = int(2 * side / A) + 4
    i, j = np.meshgrid(np.arange(-n, n), np.arange(-n, n), indexing="ij")
    mo = i.reshape(-1, 1) * a1 + j.reshape(-1, 1) * a2 + origin
    positions = np.concatenate([mo, mo + (a1 + a2) / 3])
    species = np.repeat([0, 1], len(mo))
    inside = np.all((positions > -4) & (positions < side + 4), axis=1)
    return positions[inside] / PIXEL, species[inside]


def draw(rng, rates=None):
    """Random image. rates: fraction of Mo vacancies, of single and of double S vacancies (random if not given)."""
    if rates is None:
        rates = rng.uniform(0, 0.08), rng.uniform(0, 0.15), rng.uniform(0, 0.05)
    mo, single, double = rates
    positions, species = lattice(rng)
    u = rng.uniform(size=len(species))
    atoms = np.where(species == 0, u >= mo, np.where(u < double, 0, np.where(u < single + double, 1, 2)))
    return positions, species, atoms, render(positions, species, atoms)


def expose(clean, dose, rng):
    return rng.poisson(np.clip(COUNTS * dose * clean, 0, None))
