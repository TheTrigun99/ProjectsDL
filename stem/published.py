"""Published restorers with their official weights.

    sfin        SFIN, HAADF enhancement (Li et al., CVPR 2025)
    sffn        SFFN, HAADF enhancement (Li et al., TPAMI 2026)
    tkrem       tk_r_em, model sfr_hrstem (Lobato et al., npj Comput. Mater. 2024)
    atomsegnet  AtomSegNet, Gen1 Gaussian mask (Lin et al., Sci. Rep. 2021)

The networks only work at the column size and grey levels they were trained on: SFIN, SFFN and AtomSegNet images are
resampled by `factor`, SFIN and SFFN images also get the grey levels of their training set. The output is brought back to
the grid of the input.
"""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from networks import apply, apply_tiled, build
from paths import EXTERNAL

WEIGHTS = {"sfin": "SFIN/checkpoints/ours_enhance_500.pth", "sffn": "SFFN/weights/convFuse_h3e_500.pth",
           "atomsegnet": "AtomSegNet/model_weights/Gen1-gaussianMask.pth", "tkrem": "tk_r_em/tk_r_em/models/sfr_hrstem.onnx"}
LEVELS = {"sfin": (25.9, 133.7), "sffn": (58.8, 152.1)}       # percentiles 2 and 99.8 of their training inputs


def resample(img, n):
    """Square image on an n x n grid, by zero padding or truncation in Fourier space."""
    m = len(img)
    F, o = np.fft.fftshift(np.fft.fft2(img)), abs(n - m) // 2
    if n >= m:
        G = np.zeros((n, n), complex)
        G[o:o + m, o:o + m] = F
    else:
        G = F[o:o + n, o:o + n]
    return np.fft.ifft2(np.fft.ifftshift(G)).real * (n / m) ** 2


def grey_range(img, pixel):
    """Percentiles 2 and 99.8 after a 0.4 angstrom blur."""
    return np.percentile(gaussian_filter(img, 0.4 / pixel), [2, 99.8])


def load(name, pixel, factor=1, pad=0):
    """Returns the function image -> restored image. pixel: pixel size in angstrom; pad: periodic padding (tkrem only)."""
    if name == "tkrem":
        return load_tkrem(pad)
    state = torch.load(EXTERNAL / WEIGHTS[name], map_location="cpu", weights_only=True)
    net = build(name)
    net.load_state_dict({k.removeprefix("module."): v for k, v in state.get("model_state_dict", state).items()})
    net = net.cuda().eval()

    def atomsegnet(img):
        x = resample(img, round(factor * len(img)))
        x = np.floor(255 * (x - x.min()) / np.ptp(x)) / 255           # 8-bit input, as in the official application
        return resample(apply(net, x[None])[0], len(img))

    def sfin_or_sffn(img):
        n = round(factor * len(img))
        x = resample(img, n)
        (lo, hi), (a, b) = grey_range(x, pixel / factor), LEVELS[name]
        x = np.clip(a + (b - a) * (x - lo) / (hi - lo), 0, 255)
        m = max(0, 256 - n)                                            # their training size is 256
        x = np.pad(x, (m // 2, m - m // 2), mode="symmetric")
        y = apply_tiled(lambda t: apply(net, t).clip(0, 255), x)[m // 2:m // 2 + n, m // 2:m // 2 + n]
        return resample(y, len(img))

    return atomsegnet if name == "atomsegnet" else sfin_or_sffn


def load_tkrem(pad):
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 8
    session = onnxruntime.InferenceSession(EXTERNAL / WEIGHTS["tkrem"], options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    def restore(img):
        x = np.pad(img, pad, mode="wrap").astype(np.float32)[None, :, :, None]
        y = session.run(None, {name: x})[0][0, :, :, 0]
        return y[pad:pad + len(img), pad:pad + len(img)].astype(np.float64)
    return restore
