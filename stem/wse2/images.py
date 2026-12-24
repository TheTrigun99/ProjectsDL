"""Images of monolayer WSe2 (Khan et al., npj Comput. Mater. 2023) and restorers applied to them, on 256 x 256 tiles.

    A, B         two experimental sessions, 107 and 211 images of 1024 x 1024 pixels
    simulated    107 noisy simulations by the same authors, whose lattice does not relax around the vacancies
"""
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter

from networks import apply_tiled
from paths import EXTERNAL
from published import grey_range, load, resample

FOLDERS = {"A": "Exp_STEM_DayA_107images", "B": "Exp_STEM_DayB_211images", "simulated": "Sim_STEM_pristine_0.1_noised"}
PIXEL = 0.209                                                # angstrom, from the lattice parameter
FACTOR = {"sfin": 5, "sffn": 1, "tkrem": 1, "atomsegnet": 2}     # resampling: width of a column in their training images
# Percentiles 2 and 99.8 of the training images of srtio3 at 1.6 microseconds, whose noise is the closest to these data
LEVELS = {"defects": (34.36, 166.40), "perfect": (36.17, 161.91)}


def tiles(data):
    """Yields image name, tile."""
    for f in sorted((EXTERNAL / "khan2023" / FOLDERS[data]).glob("*.tif*")):
        image = tifffile.imread(f).squeeze().astype(float)
        image = (image - image.mean()) / image.std()
        for i in range(0, 1024, 256):
            for j in range(0, 1024, 256):
                yield f.stem, image[i:i + 256, j:j + 256]


def restorer(model):
    """Function tile -> tile. gaussian (sigma 1 pixel), <network>_published or <network>_<training law of srtio3>."""
    if model == "gaussian":
        return lambda tile: gaussian_filter(tile, 1.0)
    network, law = model.split("_")
    if law == "published":
        return load(network, PIXEL, FACTOR[network], pad=24)

    from srtio3.restore import restorer as trained_on_srtio3
    from srtio3.scenes import PIXEL as TRAINING_PIXEL
    net, (a, b) = trained_on_srtio3(model), LEVELS[law]

    def restore(tile):                                       # pixel size and grey levels of the training images
        n = round(len(tile) * PIXEL / TRAINING_PIXEL)
        x = resample(tile, n)
        low, high = grey_range(x, TRAINING_PIXEL)
        m = (640 - n) // 2
        x = np.pad(a + (b - a) * (x - low) / (high - low), m, mode="reflect")
        y = apply_tiled(net, x)[m:m + n, m:m + n]
        return resample(low + (y - a) * (high - low) / (b - a), len(tile))
    return restore
