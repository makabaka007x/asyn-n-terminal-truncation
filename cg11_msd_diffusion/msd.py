"""Mean squared displacements and least-squares self-diffusion fits."""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.stats import linregress

MSD_NS = 1.0
DIFFUSION_FIT_NS = (0, 1500)
WINDOW_DIFFUSION_FIT_NS = (0, 500)
DIFFUSION_SENSITIVITY_NS = (DIFFUSION_FIT_NS, (100, 1400), (150, 1350), (200, 1300))


def msd(values):
    n, atoms, _ = values.shape
    nfft = next_fast_len(2 * n - 1, real=True)
    correlation = np.zeros(n)
    squared = np.zeros(n)
    for start in range(0, atoms, 256):
        x = values[:, start : start + 256, :].reshape(n, -1).T.astype(np.float64)
        x -= x.mean(axis=1, keepdims=True)
        squared += np.einsum("it,it->t", x, x)
        spectrum = rfft(x, n=nfft, axis=1, workers=2)
        correlation += irfft(
            np.einsum("it,it->t", spectrum.real, spectrum.real)
            + np.einsum("it,it->t", spectrum.imag, spectrum.imag),
            n=nfft,
        )[:n]
    sums = np.r_[0.0, np.cumsum(squared)]
    lag = np.arange(n)
    result = (sums[n - lag] + sums[n] - sums[lag] - 2 * correlation) / (n - lag) / atoms
    result[0] = 0
    return result


def diffusion(curve, lower, upper, interval_ns=MSD_NS):
    lags = np.arange(len(curve)) * interval_ns
    mask = (lags >= lower) & (lags <= upper)
    result = linregress(lags[mask], curve[mask])
    return result.slope / 6, result.intercept, result.rvalue**2


def window_msd(xyz, centers, start):
    interval = slice(round(start / MSD_NS), round((start + 500) / MSD_NS) + 1)
    return msd(xyz[interval]), msd(centers[interval])


def diffusion_summary(residue_msd, com_msd, fits):
    return dict(
        bead_fit=diffusion(residue_msd, *DIFFUSION_FIT_NS),
        chain_fit=diffusion(com_msd, *DIFFUSION_FIT_NS),
        D_bead_sd=float(np.std([beads[0] for beads, _ in fits], ddof=1)),
        D_chain_sd=float(np.std([chains[0] for _, chains in fits], ddof=1)),
        diffusion_fit_lag_ns=DIFFUSION_FIT_NS,
        window_diffusion_fit_lag_ns=WINDOW_DIFFUSION_FIT_NS,
        bead_sensitivity_fit_lags_ns=DIFFUSION_SENSITIVITY_NS,
        bead_sensitivity=[
            diffusion(residue_msd, *interval)[0]
            for interval in DIFFUSION_SENSITIVITY_NS
        ],
    )
