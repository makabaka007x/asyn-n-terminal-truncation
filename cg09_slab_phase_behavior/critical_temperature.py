"""Estimate regional density ratios (Fig. 6g) and extrapolate Tc (Fig. 6d and S18)."""

import argparse

import numpy as np
import pandas as pd

from settings import DATA, NAMES, OUTPUT

BETA = 0.325
PROFILE_TEMPERATURES = range(290, 381, 10)
FIT_TEMPERATURES = range(290, 361, 10)


def enrichment(central, outer):
    """Ratio of means and paired delete-one-block jackknife standard error."""
    c = np.asarray(central, dtype=float)
    o = np.asarray(outer, dtype=float)
    if c.ndim != 1 or c.shape != o.shape or c.size < 2 or not np.isfinite([c, o]).all():
        raise ValueError("Expected finite paired block densities")
    if np.any(o <= 0) or np.any(c < 0):
        raise ValueError("Invalid regional densities")
    leave_out = (c.sum() - c) / (o.sum() - o)
    return c.mean() / o.mean(), leave_out.std(ddof=0) * np.sqrt(c.size - 1)


def fit_regions(table):
    """OLS of T on the scaled half-gap, and the diameter on T."""
    v = table[table.temperature_K.isin(FIT_TEMPERATURES)].sort_values("temperature_K")
    temp = v.temperature_K.to_numpy()
    if not np.array_equal(temp, list(FIT_TEMPERATURES)):
        raise ValueError("Expected one row per temperature from 290 to 360 K")
    half = (v.central_mg_ml - v.outer_mg_ml).to_numpy() / 2
    if not np.all(np.isfinite(half) & (half > 0)):
        raise ValueError("Expected positive central-to-outer density differences")
    order = half ** (1 / BETA)
    slope, tc = np.polyfit(order, temp, 1)
    pred = slope * order + tc
    r2 = 1 - np.sum((temp - pred) ** 2) / np.sum((temp - temp.mean()) ** 2)
    diameter = np.polyfit(temp, (v.central_mg_ml + v.outer_mg_ml) / 2, 1)
    return dict(
        extrapolated_Tc_K=tc, slope=slope, diameter_slope=diameter[0],
        diameter_intercept=diameter[1], rho_c_mg_ml=np.polyval(diameter, tc),
        r_squared=r2, n_temperatures=len(temp),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", action="store_true",
                        help="Use deposited densities and the 310 K block profiles")
    original = parser.parse_args().original
    root = OUTPUT / "phase_behavior"
    if original:
        root = root / "original"
        root.mkdir(parents=True, exist_ok=True)
        data = pd.read_csv(DATA / "observables/phase-density.csv")
    else:
        data = pd.concat(
            [pd.read_csv(root / f"{t}K" / "regions.csv") for t in PROFILE_TEMPERATURES],
            ignore_index=True,
        )
        data.to_csv(root / "phase-density.csv", index=False)
    fits, ratios = [], []
    for k in NAMES:
        group = data[data.construct == k]
        fits.append(dict(construct=k, **fit_regions(group)))
        path = (DATA / "observables" / f"{k}_310K_openabc_profiles.csv" if original
                else root / "310K" / f"{k}_openabc_profiles.csv")
        z, *profiles = np.loadtxt(path, delimiter=",", skiprows=1, unpack=True)
        np.testing.assert_allclose(z, np.arange(-74.5, 75))
        blocks = np.asarray(profiles)
        if blocks.shape != (5, 150):
            raise ValueError(f"Expected five 0.5 microsecond blocks in {path}")
        central = blocks[:, abs(z) < 5].mean(axis=1)
        outer = blocks[:, abs(z) > 50].mean(axis=1)
        ratio, se = enrichment(central, outer)
        if original:
            row = group[group.temperature_K == 310].iloc[0]
            np.testing.assert_allclose([central.mean(), outer.mean()],
                                       [row.central_mg_ml, row.outer_mg_ml])
        ratios.append(dict(construct=k, temperature_K=310, density_ratio=ratio,
                           jackknife_se=se))
    pd.DataFrame(fits).to_csv(root / "exploratory_regional_fit.csv", index=False)
    pd.DataFrame(ratios).to_csv(root / "density_ratio_310K.csv", index=False)


if __name__ == "__main__":
    main()
