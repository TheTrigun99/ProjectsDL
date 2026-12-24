"""Runs one restorer on every test image.

    CUDA_VISIBLE_DEVICES=0 python -m srtio3.restore sfin_defects        retrained network: <network>_<law>
    CUDA_VISIBLE_DEVICES=0 python -m srtio3.restore sfin_published      also sffn, tkrem, atomsegnet
    python -m srtio3.restore gaussian                                   Gaussian filter, sigma 1.5 px

-> data/srtio3/restored/<model>/<case>.npy, float16 (dwell, image, y, x)
"""
import sys

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from networks import apply, build
from paths import DATA
from published import load
from srtio3.scenes import CASES, PIXEL

# Resampling of the published models: brings the width of a column (5.2 px) to the one of their training images.
FACTOR = {"sfin": 2, "sffn": 0.5, "tkrem": 1, "atomsegnet": 1}


def restorer(model):
    """Function (n, y, x) -> (n, y, x)."""
    if model == "gaussian":
        return lambda x: gaussian_filter(x, (0, 1.5, 1.5))
    network, law = model.split("_")
    if law == "published":
        f = load(network, PIXEL, FACTOR[network])
        return lambda x: np.stack([f(image.astype(float)) for image in x])
    net = build(network).cuda().eval()
    net.load_state_dict(torch.load(DATA / "srtio3" / "checkpoints" / f"{model}.pt", map_location="cuda")["net"])
    return lambda x: apply(net, x)


def main():
    model = sys.argv[1]
    f = restorer(model)
    folder = DATA / "srtio3" / "restored" / model
    folder.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        noisy = np.load(DATA / "srtio3" / "test" / f"{case}.npz")["noisy"]
        np.save(folder / f"{case}.npy", np.stack([f(x) for x in noisy]).astype(np.float16))
        print(model, case, flush=True)


if __name__ == "__main__":
    main()
