"""Test images: 200 scenes per case of scenes.CASES, each with the noise of every test dwell time.

    python -m srtio3.make_test      -> data/srtio3/test/<case>.npz
"""
from multiprocessing import Pool

import numpy as np

from paths import DATA
from srtio3.scenes import CASES, TEST_DWELLS, add_noise, scene

N = 200


def one_scene(args):
    case, i = args
    k = list(CASES).index(case)
    s = scene(np.random.default_rng([1000 + k, i]), case=case)
    noisy, brightness = zip(*[add_noise(s["clean"], dwell, np.random.default_rng([2000 + k, j, i]))
                              for j, dwell in enumerate(TEST_DWELLS)])
    return {**s, "noisy": np.stack(noisy), "brightness": np.array(brightness)}


def main():
    folder = DATA / "srtio3" / "test"
    folder.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        with Pool(12) as pool:
            scenes = pool.map(one_scene, [(case, i) for i in range(N)])
        image = np.concatenate([np.full(len(s["sites"]), i) for i, s in enumerate(scenes)])
        np.savez(folder / f"{case}.npz",
                 noisy=np.stack([s["noisy"] for s in scenes], axis=1).astype(np.float32),        # dwell, image, y, x
                 brightness=np.stack([s["brightness"] for s in scenes], axis=1),                 # dwell, image
                 clean=np.stack([s["clean"] for s in scenes]).astype(np.float32),
                 perfect=np.stack([s["perfect"] for s in scenes]).astype(np.float32),
                 image=image,                                                                    # image of each site
                 sites=np.concatenate([s["sites"] for s in scenes]),
                 shifts=np.concatenate([s["shifts"] for s in scenes]),
                 holes=np.stack([s["hole"] for s in scenes]))
        print(case, sum((s["sites"][:, 3] > 0).sum() for s in scenes), "defects", flush=True)


if __name__ == "__main__":
    main()
