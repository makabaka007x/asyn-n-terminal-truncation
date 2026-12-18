import numpy as np
import pandas as pd

from aa01_system_setup.constructs import NFRAMES, OUT, SYSTEMS, WINDOWS

CORE = {
    s["key"]: pd.read_csv(OUT / "data/core" / (s["key"] + "_per_frame_0-400ns.csv"))
    for s in SYSTEMS
}


def occupied_bins():
    gas_constant = 0.00831446261815324
    thermal = gas_constant * 300
    xs = [
        CORE[s["key"]].loc[WINDOWS["100-400ns"], "rg_whole_A"].to_numpy()
        for s in SYSTEMS
    ]
    xlow = np.floor(min(x.min() for x in xs) / 0.5) * 0.5
    xhigh = np.ceil(max(x.max() for x in xs) / 0.5) * 0.5
    xedges = np.arange(xlow, xhigh + 0.125001, 0.25)
    for state in ["beta", "helix", "unstructured"]:
        ys = [
            CORE[s["key"]].loc[WINDOWS["100-400ns"], f"{state}_fraction"].to_numpy()
            * 100
            for s in SYSTEMS
        ]
        yedges = np.arange(0.0, 100.00001, 1.0)
        for system, x, y in zip(SYSTEMS, xs, ys):
            count, _, _ = np.histogram2d(x, y, bins=[xedges, yedges])
            if count.sum() != NFRAMES:
                raise ValueError("FEL omitted raw observations")
            probability = count / count.sum()
            raw_energy = np.full(count.shape, np.nan)
            positive = count > 0
            raw_energy[positive] = -thermal * np.log(count[positive] / count.max())

            grid = np.indices(count.shape)
            i, j = [a[positive] for a in grid]
            pd.DataFrame(
                dict(
                    Rg_lower_A=xedges[i],
                    Rg_upper_A=xedges[i + 1],
                    percent_lower=yedges[j],
                    percent_upper=yedges[j + 1],
                    n=count[positive].astype(int),
                    probability=probability[positive],
                    delta_G_kJ_mol=raw_energy[positive],
                )
            ).to_csv(OUT / "data/FEL" / f"{system['key']}_{state}.csv", index=False)


if __name__ == "__main__":
    occupied_bins()
