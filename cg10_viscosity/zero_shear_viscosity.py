"""Compare direct and four-mode Maxwell Green–Kubo viscosity estimates."""

import json
from itertools import product

import numpy as np
from scipy.optimize import nnls

from cg10_viscosity.cube_transport import (
    NAMES,
    OUT,
    ROOT,
    WINDOWS,
    green_kubo,
    pressures,
)

DIRECT_WINDOWS_NS = ((15, 25), (20, 40), (35, 50))
DIRECT_WINDOW_NS = (20, 40)
FIT_START_PS = 10
FIT_END_PS = 20_000
LONGEST_MODE_PS = 10_000
WINDOW_LENGTH_PS = 500_000


def direct_estimate(curve, interval_ps, window=DIRECT_WINDOW_NS):
    start, stop = (round(edge * 1000 / interval_ps) for edge in window)
    return float(np.mean(curve[start : stop + 1]))


def maxwell_estimates(curves, interval_ps, start_ps, end_ps, longest_mode_ps):
    """Fit the signed bin means and integrate four nonnegative Maxwell amplitudes."""
    lag = np.arange(curves.shape[-1]) * interval_ps
    times = np.geomspace(start_ps, longest_mode_ps, 4)
    edges = np.rint(
        np.geomspace(start_ps / interval_ps, end_ps / interval_ps, 45)
    ).astype(int)
    edges = np.unique(edges)
    bins = [slice(left, right) for left, right in zip(edges, edges[1:])]
    basis = np.exp(-lag[:, None] / times)
    design = np.asarray([basis[section].mean(axis=0) for section in bins])
    signed_means = np.stack(
        [curves[:, 0, section].mean(axis=-1) for section in bins], axis=-1
    )
    bin_sd = signed_means[1:].std(axis=0, ddof=1)
    sigma = np.maximum(bin_sd, max(1.0, np.percentile(bin_sd, 15)))
    split = edges[0]
    fits = []
    for mean, integral in zip(signed_means, curves[:, 1]):
        amps, _ = nnls(design / sigma[:, None], mean / sigma)
        tail = float(np.dot(amps * times, basis[split]) * 1e-9)
        short = float(integral[split])
        fits.append(
            dict(
                estimate=short + tail,
                short=short,
                tail=tail,
                amplitudes_pa=amps.tolist(),
                modes_ps=times.tolist(),
                split_ps=int(lag[split]),
                fit_end_ps=end_ps,
                weighted_rms=float(
                    np.sqrt(np.mean(((design @ amps - mean) / sigma) ** 2))
                ),
            )
        )
    return fits


def analyze(name):
    base = ROOT / "cube" / name / "310K"
    target = json.loads((base / "target.json").read_text())
    samples = pressures(base, target["side_nm"])
    selections = [samples] + [
        samples[start * 1000 : start * 1000 + WINDOW_LENGTH_PS] for start in WINDOWS
    ]
    profiles = {}
    for dt in (1, 2):
        profiles[dt] = np.array(
            [
                green_kubo(selection[::dt], target["side_nm"], dt)
                for selection in selections
            ]
        )

    previous = np.loadtxt(
        OUT / name / "green-kubo.csv",
        delimiter=",",
        skiprows=1,
        usecols=(1, 2),
        unpack=True,
    )
    np.testing.assert_allclose(previous, profiles[1][0], rtol=1e-7, atol=1e-6)

    methods = {}
    for dt, curves in profiles.items():
        direct = [direct_estimate(integral, dt) for integral in curves[:, 1]]
        fits = maxwell_estimates(curves, dt, FIT_START_PS, FIT_END_PS, LONGEST_MODE_PS)
        cut_sensitivity = [
            dict(window_ns=window, estimate=direct_estimate(curves[0, 1], dt, window))
            for window in DIRECT_WINDOWS_NS
        ]
        methods[str(dt)] = dict(
            direct=dict(
                estimate=direct[0],
                sd=float(np.std(direct[1:], ddof=1)),
                windows=direct[1:],
                sensitivity=cut_sensitivity,
            ),
            maxwell=dict(
                **fits[0],
                sd=float(np.std([fit["estimate"] for fit in fits[1:]], ddof=1)),
                windows=fits[1:],
            ),
        )

    sensitivity = []
    for start, end, longest in product(
        (6, 10, 20), (12_000, 20_000, 30_000), (5_000, 10_000, 20_000)
    ):
        fit = maxwell_estimates(profiles[1], 1, start, end, longest)[0]
        sensitivity.append(
            dict(
                start_ps=start,
                end_ps=end,
                longest_mode_ps=longest,
                estimate=fit["estimate"],
            )
        )

    result = dict(
        construct=name,
        n_pressure_samples=len(samples),
        direct_average_window_ns=DIRECT_WINDOW_NS,
        windows_ns=[(1000 + start, 1500 + start) for start in WINDOWS],
        sampling_ps=methods,
        maxwell_sensitivity=sensitivity,
    )
    destination = OUT / name / "viscosity-methods.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        name,
        [
            (
                dt,
                round(method["direct"]["estimate"], 4),
                round(method["maxwell"]["estimate"], 4),
            )
            for dt, method in methods.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    import sys

    for construct in sys.argv[1:] or NAMES:
        analyze(construct)
