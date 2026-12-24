"""Training images (20 000, clean: the noise is drawn during training) and test images (200, with the truth).

    python -m mos2.make_data      -> data/mos2/train.npy, data/mos2/test.npz

Vacancy rates (Mo, single S, double S): random in training, 4 / 7.5 / 2.5 % on average; 5 / 10 / 3 % in the test images.
"""
from multiprocessing import Pool

import numpy as np

from mos2.simulate import draw
from paths import DATA


def one(args):
    seed, rates = args
    positions, species, atoms, clean = draw(np.random.default_rng(seed), rates)
    return np.c_[positions, species, atoms], clean.astype(np.float32)


if __name__ == "__main__":
    with Pool(12) as pool:
        np.save(DATA / "mos2" / "train.npy", np.stack([clean for _, clean in pool.map(one, [(s, None) for s in range(20000)], 64)]))
        test = pool.map(one, [(10 ** 6 + s, (0.05, 0.10, 0.03)) for s in range(200)])
    np.savez(DATA / "mos2" / "test.npz", clean=np.stack([clean for _, clean in test]),
             columns=np.concatenate([columns for columns, _ in test]),                       # y, x, species, atoms
             image=np.concatenate([np.full(len(columns), i) for i, (columns, _) in enumerate(test)]))
