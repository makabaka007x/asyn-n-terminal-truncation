"""Refit the original 0.5 ns lag series recorded before coordinate decimation."""

import csv

import numpy as np

from settings import DATA, NAMES, OUTPUT
from transport.cube_transport import DIFFUSION_FIT_NS, diffusion


def main():
    out = OUTPUT / "transport/original"
    out.mkdir(exist_ok=True, parents=True)
    with (out / "diffusion.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "construct",
                "observable",
                "diffusion_nm2_ns",
                "intercept_nm2",
                "r_squared",
            ]
        )
        for name in NAMES:
            t, origins, beads, centers = np.loadtxt(
                DATA / "observables" / f"{name}-MSD.csv",
                delimiter=",",
                skiprows=1,
                unpack=True,
            )
            np.testing.assert_array_equal(t, np.arange(3001) * 0.5)
            np.testing.assert_array_equal(origins, np.arange(3001, 0, -1))
            for key, curve in (("bead", beads), ("chain_com", centers)):
                fit = diffusion(curve, *DIFFUSION_FIT_NS, interval_ns=0.5)
                writer.writerow([name, key, *fit])


if __name__ == "__main__":
    main()
