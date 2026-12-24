"""How many atoms in a column? Two readers that see the same window and know the neighbouring columns.

    log_likelihoods()   from the counts: exact Poisson likelihood of each hypothesis. With a prior on the vacancy rates it
                        gives the Bayesian posterior: no reader can have a lower error rate.
    closest()           from a restored image: hypothesis whose image is the closest
"""
import numpy as np

from mos2.simulate import COUNTS, SIZE, render

W = 16                                                       # half window, pixels


def windows(positions, species, atoms, clean):
    """For each column at least W pixels from the border: its index, its window, the image of its neighbours and the image
    of each hypothesis (0 to 1 atom for Mo, 0 to 2 for S)."""
    out = []
    for c in np.flatnonzero(np.all((positions >= W) & (positions < SIZE - W - 0.5), axis=1)):
        y, x = np.round(positions[c]).astype(int)
        window = np.s_[y - W:y + W + 1, x - W:x + W + 1]
        hypotheses = np.stack([render(positions[c:c + 1], species[c:c + 1], np.array([k]), pad=0)[window]
                               for k in range(2 + species[c])])
        out.append((c, window, clean[window] - hypotheses[atoms[c]], hypotheses))
    return out


def log_likelihoods(columns, counts, dose):
    """(column, hypothesis); -inf for two atoms in a Mo column."""
    out = np.full((len(columns), 3), -np.inf)
    for row, (_, window, neighbours, hypotheses) in zip(out, columns):
        mean = np.clip(COUNTS * dose * (neighbours + hypotheses), 1e-9, None)
        row[:len(hypotheses)] = (counts[window] * np.log(mean) - mean).sum((1, 2))
    return out


def closest(columns, image):
    return np.array([((image[window] - neighbours - hypotheses) ** 2).sum((1, 2)).argmin()
                     for _, window, neighbours, hypotheses in columns])
