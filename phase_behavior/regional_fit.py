"""Exploratory Fig. 6d/S18 extrapolation from regional densities, separate from the stable-coexistence screen."""

import argparse

import numpy as np
import pandas as pd

from settings import DATA, OUTPUT

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--original",
    action="store_true",
    help="Fit the archived full-sampling density table",
)
if parser.parse_args().original:
    root = OUTPUT / "phase_behavior/original"
    root.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DATA / "observables/phase-density.csv")
else:
    root = OUTPUT / "phase_behavior"
    d = pd.concat(
        [pd.read_csv(root / f"{t}K" / "regions.csv") for t in range(290, 361, 10)],
        ignore_index=True,
    )
    d.to_csv(root / "phase-density.csv", index=False)
rows = []
for k, g in d.groupby("construct", sort=False):
    v = g[g.temperature_K.between(290, 350)].sort_values("temperature_K")
    temp = v.temperature_K.to_numpy()
    np.testing.assert_array_equal(temp, np.arange(290, 351, 10))
    half = (v.central_mg_ml - v.outer_mg_ml).to_numpy() / 2
    assert np.all(half > 0)
    slope, tc = np.polyfit(half ** (1 / 0.325), temp, 1)
    diameter = np.polyfit(temp, (v.central_mg_ml + v.outer_mg_ml) / 2, 1)
    rows.append([k, tc, slope, *diameter, np.polyval(diameter, tc)])
pd.DataFrame(
    rows,
    columns=[
        "construct",
        "extrapolated_Tc_K",
        "slope",
        "diameter_slope",
        "diameter_intercept",
        "rho_c_mg_ml",
    ],
).to_csv(root / "exploratory_regional_fit.csv", index=False)
