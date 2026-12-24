"""Se sites of a HAADF image of monolayer WSe2 and their contrast, read on the image alone."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

BORDER = 6                                                   # pixels


def sites(image):
    """Positions (y, x) of the Se sites and of the hollow sites (centres of the hexagons).
    A W column has Se in three directions and hollow sites in the three opposite ones."""
    s = gaussian_filter(image, 1.5)
    peaks = np.argwhere((s == maximum_filter(s, 5)) & (s > np.percentile(s, 30))).astype(float)
    peaks = peaks[np.all((peaks > 0) & (peaks < len(s) - 1), axis=1)]        # a maximum on the border is not a column
    distance, neighbours = cKDTree(peaks).query(peaks, k=4)
    length = np.median(distance[:, 1:])
    v = (peaks[neighbours[:, 1:]] - peaks[:, None]).reshape(-1, 2)
    v = v[np.abs(np.hypot(*v.T) - length) < 0.25 * length]
    angle = np.angle(np.mean(np.exp(6j * np.arctan2(v[:, 0], v[:, 1])))) / 6
    bonds = [length * np.array([np.sin(a), np.cos(a)]) for a in angle + np.arange(3) * 2 * np.pi / 3]

    def value(p):
        y, x = np.clip(np.round(p).astype(int), 0, len(s) - 1).T
        return s[y, x]

    is_w = np.mean([value(peaks + b) - value(peaks - b) for b in bonds], axis=0) > 0
    if np.median(value(peaks[~is_w])) > np.median(value(peaks[is_w])):       # W is the brightest column
        bonds, is_w = [-b for b in bonds], ~is_w
    w = peaks[is_w]
    twins = cKDTree(w).query_pairs(0.4 * length, output_type="ndarray")      # two noise maxima on the same column
    w = np.delete(w, np.unique(twins[:, 1]), axis=0)
    return [p[np.all((p >= BORDER) & (p < len(s) - BORDER), axis=1)] for p in (w + bonds[0], w - bonds[0])]


def disk(image, positions, r=2):
    """Pixels within r of each position: array (position, pixel)."""
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1].reshape(2, -1)
    inside = dy ** 2 + dx ** 2 <= r * r
    y, x = np.round(positions).astype(int).T[..., None]
    return image[y + dy[inside], x + dx[inside]]


def disk_mean(image, positions):
    return disk(image, positions).mean(1)


def contrast(image, se, hollow):
    """0 = as dark as the hollow sites, 1 = median of the six nearest Se sites."""
    s = disk_mean(image, se) - np.median(disk_mean(image, hollow))
    return s / np.median(s[cKDTree(se).query(se, k=7)[1][:, 1:]], axis=1)


def vacancy_probability(contrasts):
    """Function contrast -> probability of a vacancy, from a mixture fitted by EM: vacancies, full columns (Gaussians) and a
    uniform background for the misplaced sites."""
    r = np.clip(contrasts[np.isfinite(contrasts)], -0.5, 2.5)[:, None]
    mean = np.percentile(r, [1.5, 50])
    std = np.array([0.1, 1.4826 * np.median(np.abs(r - mean[1]))])
    weight = np.array([0.03, 0.95, 0.02])

    def gaussians(r):
        return weight[:2] * np.exp(-(r - mean) ** 2 / (2 * std ** 2)) / (std * np.sqrt(2 * np.pi))

    for _ in range(400):
        p = np.c_[gaussians(r), np.full(len(r), weight[2] / 3)]
        p /= p.sum(1, keepdims=True)
        weight = p.mean(0)
        mean = (p[:, :2] * r).sum(0) / p[:, :2].sum(0)
        std = np.sqrt((p[:, :2] * (r - mean) ** 2).sum(0) / p[:, :2].sum(0))

    def probability(contrasts):
        p = gaussians(contrasts[:, None])
        return p[:, 0] / (p.sum(1) + 1e-300)
    return probability
