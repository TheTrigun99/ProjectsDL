"""Compares each reader with the ideal observer, the exact Bayesian posterior of every column given its counts.

    python -m mos2.analyse      -> results/mos2.csv

    reader      image that is read              ideal counterpart
    counts      the counts themselves           maximum of the likelihood, no prior
    l1          L1 restoration                  median of the posterior
    diffusion   one sample                      one draw from the posterior

The posterior depends on the vacancy rates that are assumed: those of the test images, or the mean training rates.
"""
import numpy as np

from mos2.evaluate import DOSES
from paths import DATA, RESULTS

# rates of 0, 1, 2 atoms in the Mo and in the S columns
PRIORS = {"test": [[0.05, 0.95, 0], [0.03, 0.10, 0.87]], "training": [[0.04, 0.96, 0], [0.025, 0.075, 0.90]]}
# species, true number of atoms, sign of the error
ERRORS = {"single S vacancy filled": (1, 1, 1), "double S vacancy filled": (1, 0, 1), "Mo vacancy filled": (0, 0, 1),
          "full S column emptied": (1, 2, -1)}


def posterior(z, prior=None):
    """Probability of 0, 1, 2 atoms in each column."""
    log_p = z["log_likelihoods"]
    if prior:
        with np.errstate(divide="ignore"):
            log_p = log_p + np.log(PRIORS[prior])[z["species"]]
    p = np.exp(log_p - log_p.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def error_rate(readings, atoms, sign):
    """Share of the readings above (sign = 1) or below (-1) the truth, for each column."""
    return (sign * (readings.reshape(len(atoms), -1) - atoms[:, None]) > 0).mean(1)


def ideal_error_rate(reader, z, prior, sign):
    atoms, p = z["atoms"], posterior(z, None if reader == "counts" else prior)
    if reader == "counts":
        return error_rate(p.argmax(1), atoms, sign)
    if reader == "l1":
        return error_rate((p.cumsum(1) < 0.5).sum(1), atoms, sign)
    return (p * (sign * (np.arange(3) - atoms[:, None]) > 0)).sum(1)


def main():
    z = dict(np.load(DATA / "mos2" / "readings.npz"))
    n = z["image"].max() + 1
    draws = np.random.default_rng(0).integers(0, n, (2000, n))

    def interval(x, m):                                      # bootstrap over the images
        total, count = (np.bincount(z["image"][m], weights=w, minlength=n)[draws].sum(1) for w in (x[m], np.ones(m.sum())))
        return np.percentile(total / count, [2.5, 97.5])

    lines = ["error,dose,columns,reader,rate,lo,hi,ideal_test_prior,ideal_training_prior"]
    for name, (species, atoms, sign) in ERRORS.items():
        for reader in ("counts", "l1", "diffusion"):
            x = error_rate(z[reader], z["atoms"], sign)
            ideal = [ideal_error_rate(reader, z, prior, sign) for prior in PRIORS]
            for dose in DOSES:
                m = (z["species"] == species) & (z["atoms"] == atoms) & (z["dose"] == dose)
                values = [x[m].mean(), *interval(x, m), *[y[m].mean() for y in ideal]]
                lines.append(f"{name},{dose},{m.sum()},{reader}," + ",".join(f"{v:.4f}" for v in values))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "mos2.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    shown = (z["species"] == 1) & (z["atoms"] == 1) & (posterior(z)[:, 1] >= 0.99)
    for dose in (5000, 10000):
        m = shown & (z["dose"] == dose)
        print(f"vacancies that the counts show (likelihood 99 %), {dose} e-/A^2: {m.sum()}, filled by l1 "
              f"{100 * error_rate(z['l1'], z['atoms'], 1)[m].mean():.1f} %, by diffusion {100 * error_rate(z['diffusion'], z['atoms'], 1)[m].mean():.1f} %")


if __name__ == "__main__":
    main()
