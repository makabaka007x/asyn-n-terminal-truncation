"""Check paired block errors and temperature selection without simulation files."""

import unittest

import numpy as np
import pandas as pd

from cg09_slab_phase_behavior.critical_temperature import (
    BETA,
    FIT_TEMPERATURES,
    PROFILE_TEMPERATURES,
    enrichment,
    fit_regions,
)


class TestRegionalFit(unittest.TestCase):
    def test_paired_blocks(self):
        outer = np.arange(1.0, 6.0)
        central = 3 * outer + 2
        ratio, error = enrichment(central, outer)
        self.assertAlmostEqual(ratio, central.mean() / outer.mean())
        self.assertNotAlmostEqual(ratio, np.mean(central / outer))
        estimates = [
            np.delete(central, i).mean() / np.delete(outer, i).mean()
            for i in range(5)
        ]
        self.assertAlmostEqual(error, np.sqrt(0.8 * np.sum(
            (estimates - np.mean(estimates)) ** 2
        )))
        self.assertAlmostEqual(enrichment(3 * outer, outer)[1], 0.0)

    def test_profile_only_temperatures(self):
        t = np.array(PROFILE_TEMPERATURES)
        self.assertEqual(t.tolist(), list(range(290, 381, 10)))
        self.assertEqual(list(FIT_TEMPERATURES), list(range(290, 361, 10)))
        gap = np.maximum(367 - t, 0) ** BETA
        df = pd.DataFrame(dict(
            temperature_K=t, central_mg_ml=50 + gap, outer_mg_ml=50 - gap
        ))
        df.loc[t > 360, "central_mg_ml"] = 100
        fit = fit_regions(df)
        self.assertEqual(fit["n_temperatures"], 8)
        self.assertAlmostEqual(fit["extrapolated_Tc_K"], 367)
        self.assertAlmostEqual(fit["rho_c_mg_ml"], 50)
        self.assertAlmostEqual(fit["r_squared"], 1)
        with self.assertRaises(ValueError):
            fit_regions(df[t != 360])


if __name__ == "__main__":
    unittest.main()
