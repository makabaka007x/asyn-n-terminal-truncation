"""Analyze the cubic NVT production trajectories at 310 K."""

import csv
import json

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.integrate import cumulative_trapezoid
from scipy.stats import linregress

from cg_io.trajectory import chain as load_chain
from cg_io.trajectory import frames
from settings import DATA, NAMES, OUTPUT

ROOT = DATA / "cg"
OUT = OUTPUT / "transport"
FIRST = 100_000_000
LAST = 250_000_000
FRAME = 100_000
PRESSURE = 100
MSD_NS = 1.0
WINDOWS = tuple(range(0, 1001, 250))
DIFFUSION_FIT_NS = (0, 1500)
WINDOW_DIFFUSION_FIT_NS = (0, 500)
DIFFUSION_SENSITIVITY_NS = (DIFFUSION_FIT_NS, (100, 1400), (150, 1350), (200, 1300))
CUTS_NS = np.array([0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50])


def write_csv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def nearest(delta, side):
    return delta - side * np.rint(delta / side)


def coordinates(directory, masses, side):

    nframes = round(1500 / MSD_NS) + 1
    xyz = np.empty((nframes, 100 * len(masses), 3), dtype=np.float32)
    centers = np.empty((nframes, 100, 3), dtype=np.float32)
    power = np.empty((nframes, 3))
    weights = masses / masses.sum()
    previous = None
    expected = FIRST
    saved = 0

    for ns, frame in frames(directory, 1000, 2500, np.repeat(side, 3)):
        step = ns * FRAME
        chain = frame.reshape(100, -1, 3)
        offsets = np.cumsum(nearest(np.diff(chain, axis=1), side), axis=1)
        internal = np.concatenate((np.zeros_like(chain[:, :1]), offsets), axis=1)
        internal -= np.einsum("cri,r->ci", internal, weights)[:, None, :]
        wrapped = chain[:, 0] + np.einsum("cri,r->ci", offsets, weights[1:])
        if previous is None:
            com = wrapped.astype(float)
        else:
            com += nearest(wrapped - previous, side)
        previous = wrapped
        drift = com.mean(axis=0)
        centers[saved] = com - drift
        xyz[saved] = (internal + (com - drift)[:, None, :]).reshape(-1, 3)
        phases = np.exp(2j * np.pi * chain / side)
        power[saved] = np.abs(np.einsum("cri,r->i", phases, weights) / 100) ** 2
        saved += 1

        expected = step + FRAME
    if saved != nframes or expected != LAST + FRAME:
        raise ValueError(
            f"Incomplete trajectory: {saved} saved frames, next step {expected}"
        )
    return xyz, centers, power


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


def pressures(directory, side):

    data = np.loadtxt(
        directory / "pressure.csv.gz",
        delimiter=",",
        skiprows=1,
        usecols=(0, 2, 3, 4, 5, 6, 7, 8, 9),
    )
    data = data[(data[:, 0] > FIRST) & (data[:, 0] <= LAST)]
    np.testing.assert_array_equal(
        data[:, 0], np.arange(FIRST + PRESSURE, LAST + 1, PRESSURE)
    )
    np.testing.assert_allclose(data[:, 1], side**3)
    np.testing.assert_allclose(data[:, 8], side)
    if not np.all(np.isfinite(data)):
        raise ValueError("Nonfinite pressure data")
    return data[:, 2:8]


def green_kubo(pressure, side, interval_ps=1):
    xx, yy, zz, xy, xz, yz = pressure.T
    stress = np.array(
        [
            xy,
            xz,
            yz,
            (xx - yy) / np.sqrt(6),
            (xx - zz) / np.sqrt(6),
            (yy - zz) / np.sqrt(6),
        ]
    )
    stress -= stress.mean(axis=1, keepdims=True)
    n = stress.shape[1]
    nfft = next_fast_len(2 * n - 1, real=True)
    spectrum = rfft(stress, n=nfft, axis=1, workers=2)
    power = np.sum(spectrum.real**2 + spectrum.imag**2, axis=0)
    max_lag = round(50_000 / interval_ps)
    lag = np.arange(max_lag + 1)
    correlation = irfft(power, n=nfft)[: max_lag + 1] / (n - lag)
    modulus = correlation * 1e10 * side**3 * 1e-27 / (5 * 1.380649e-23 * 310)
    eta = cumulative_trapezoid(modulus, dx=interval_ps * 1e-9, initial=0)
    return modulus, eta


def analyze(name):
    base = ROOT / "cube" / name / "310K"
    target = json.loads((base / "target.json").read_text())

    _, masses = load_chain(name)
    np.testing.assert_allclose(masses.sum(), target["molar_mass_g_mol"])
    side = target["side_nm"]
    directory = base
    xyz, centers, density = coordinates(directory, masses, side)
    residue_msd = msd(xyz)
    com_msd = msd(centers)
    pressure = pressures(directory, side)
    modulus, eta = green_kubo(pressure, side)
    _, eta2 = green_kubo(pressure[::2], side, 2)
    rows, fits = [], []
    for start in WINDOWS:
        b, c = (
            diffusion(curve, *WINDOW_DIFFUSION_FIT_NS)
            for curve in window_msd(xyz, centers, start)
        )
        fits.append((b, c))
        _, integral = green_kubo(pressure[1000 * start : 1000 * (start + 500)], side)
        rows.append(
            [
                start + 1000,
                start + 1500,
                *b,
                *c,
                *integral[(1000 * CUTS_NS).astype(int)],
            ]
        )
    cut_idx = (1000 * CUTS_NS).astype(int)
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    lags = np.arange(len(residue_msd)) * MSD_NS
    write_csv(
        out / "MSD.csv",
        ("lag_ns", "origins", "bead_msd_nm2", "chain_com_msd_nm2"),
        zip(lags, len(lags) - np.arange(len(lags)), residue_msd, com_msd),
    )
    write_csv(
        out / "green-kubo.csv",
        ("lag_ps", "G_Pa", "eta_mPa_s"),
        zip(np.arange(len(eta)), modulus, eta),
    )
    write_csv(
        out / "density-modes.csv",
        ("production_ns", "x_mode_power", "y_mode_power", "z_mode_power"),
        zip(lags + 1000, *density.T),
    )
    write_csv(
        out / "transport-windows.csv",
        (
            "start_ns",
            "end_ns",
            "bead_D_nm2_ns",
            "bead_fit_intercept",
            "bead_r2",
            "COM_D_nm2_ns",
            "COM_fit_intercept",
            "COM_r2",
            *(f"eta_{t:g}ns_mPa_s" for t in CUTS_NS),
        ),
        rows,
    )
    result = dict(
        target,
        **diffusion_summary(residue_msd, com_msd, fits),
        viscosity_cut_ns=CUTS_NS.tolist(),
        eta_cut=eta[cut_idx].tolist(),
        eta_cut_2ps=eta2[cut_idx // 2].tolist(),
        eta_cut_sd=np.asarray(rows)[:, 8:].std(axis=0, ddof=1).tolist(),
        mean_density_mode=density.mean(axis=0).tolist(),
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("constructs", nargs="*")

    args = parser.parse_args()
    action = analyze
    for construct in args.constructs or NAMES:
        if construct not in NAMES:
            parser.error(f"Unknown construct: {construct}")
        action(construct)
