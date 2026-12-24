"""Noise that a restorer leaves in the experimental images of WSe2. To be read with the kept contraction: a restorer that does
nothing keeps all of it.

    CUDA_VISIBLE_DEVICES=0 python -m wse2.noise      -> results/wse2/noise.csv

noise = standard deviation inside the hollow sites / contrast of the Se columns
left  = noise of the restored tile / noise of the raw tile, median over one tile in 81
"""
import numpy as np

from paths import RESULTS
from wse2.figures import MODELS
from wse2.images import restorer, tiles
from wse2.lattice import disk, disk_mean, sites


def noise(image, se, hollow):
    contrast = np.median(disk_mean(image, se)) - np.median(disk_mean(image, hollow))
    return np.sqrt(disk(image, hollow).var(1).mean()) / contrast


def main():
    selection = {data: [(t, *sites(t)) for _, t in list(tiles(data))[::81]] for data in "AB"}
    lines = ["model,data,tiles,left"]
    for model in MODELS:
        f = restorer(model)
        for data, T in selection.items():
            left = np.median([noise(f(t), se, hollow) / noise(t, se, hollow) for t, se, hollow in T])
            lines.append(f"{model},{data},{len(T)},{left:.3f}")
            print(lines[-1], flush=True)
    (RESULTS / "wse2" / "noise.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
