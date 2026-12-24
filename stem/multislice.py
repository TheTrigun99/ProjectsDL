"""STEM multislice simulation on the GPU: potential and probe from abTEM, propagation in PyTorch.

    python multislice.py      checks it against abTEM on a small crystal
"""
import abtem
import numpy as np
import torch
from abtem.antialias import antialias_aperture
from abtem.core.energy import energy2sigma, energy2wavelength


def potential(atoms, gpts, dz):
    """Projected potential of ASE atoms or abtem.FrozenPhonons: array (configuration, slice, x, y), slice thicknesses and
    pixel size in angstrom."""
    p = abtem.Potential(atoms, gpts=gpts, slice_thickness=dz, projection="infinite", parametrization="lobato", device="cpu")
    v = np.asarray(p.build().compute(progress_bar=False).array, dtype=np.float32)
    return v.reshape(-1, *v.shape[-3:]), np.asarray(p.slice_thickness), p.sampling


@torch.no_grad()
def scan(v, dz, sampling, energy, semiangle, detector, positions, batch=32):
    """Fraction of the beam scattered between detector = (inner, outer) mrad, for each probe position (x, y) in angstrom.
    Average over the configurations of the potential."""
    gpts = v.shape[-2:]
    kx, ky = (np.fft.fftfreq(n, d) for n, d in zip(gpts, sampling))
    k2 = kx[:, None] ** 2 + ky[None] ** 2
    wavelength = energy2wavelength(energy)
    angle = 1e3 * wavelength * np.sqrt(k2)
    aperture = antialias_aperture(gpts, sampling, np)

    def gpu(a, dtype):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device="cuda")

    dz = np.round(dz, 8)
    propagators = {d: gpu(np.exp(-1j * np.pi * wavelength * d * k2) * aperture, torch.complex64) for d in set(dz)}
    aperture = gpu(aperture, torch.float32)
    collected = gpu((angle >= detector[0]) & (angle < detector[1]), torch.float32)
    kx, ky = gpu(kx[:, None], torch.float32), gpu(ky[None], torch.float32)
    positions = gpu(positions, torch.float32)

    probe = abtem.Probe(semiangle_cutoff=semiangle, energy=energy, gpts=gpts, sampling=sampling, device="cpu")
    probe = np.abs(np.fft.fft2(probe.build().compute(progress_bar=False).array))    # aberration-free: the aperture itself
    probe = gpu(probe * np.sqrt(probe.size / (probe ** 2).sum()), torch.complex64)  # one electron

    signal = torch.zeros(len(positions), dtype=torch.float64, device="cuda")
    for slices in v:
        t = torch.exp(1j * energy2sigma(energy) * gpu(slices, torch.complex64))
        t = torch.fft.ifft2(torch.fft.fft2(t) * aperture)
        for i in range(0, len(positions), batch):
            x, y = positions[i:i + batch].T[..., None, None]
            psi = torch.fft.ifft2(probe * torch.exp(-2j * np.pi * (x * kx + y * ky)))
            for s, d in enumerate(dz):
                psi = torch.fft.ifft2(torch.fft.fft2(psi * t[s]) * propagators[d])
            intensity = torch.fft.fft2(psi).abs() ** 2 / probe.numel()
            signal[i:i + batch] += (intensity * collected).sum((1, 2)).double()
    return (signal / len(v)).cpu().numpy()


if __name__ == "__main__":
    from ase.build import mx2
    abtem.config.set({"device": "cpu", "fft": "fftw"})
    atoms = abtem.orthogonalize_cell(mx2("MoS2", a=3.16, thickness=3.12, vacuum=4.0)) * (3, 2, 1)
    gpts, end = (240, 276), atoms.cell.lengths()[:2] / (3, 2)
    grid = abtem.GridScan(start=(0, 0), end=end, gpts=(6, 10), endpoint=False)
    reference = abtem.Probe(energy=80e3, semiangle_cutoff=25).scan(
        abtem.Potential(atoms, gpts=gpts, slice_thickness=0.5, projection="infinite"), scan=grid,
        detectors=abtem.AnnularDetector(60, 200)).compute(progress_bar=False).array
    ours = scan(*potential(atoms, gpts, 0.5), 80e3, 25, (60, 200), grid.get_positions().reshape(-1, 2)).reshape(6, 10)
    print("ours / abTEM: mean %.5f, largest deviation %.1e" % ((ours / reference).mean(), np.abs(ours / reference - 1).max()))
