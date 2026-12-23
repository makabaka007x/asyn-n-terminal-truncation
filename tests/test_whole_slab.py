"""Regression checks for whole-slab contacts using synthetic arrays."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from cg12_contacts_310k.regional_probabilities import (
    DIRECTED_PAIRS, N_BLOCKS, N_CHAINS, N_FRAMES,
    class_differences, pair_summary, region_means, site_contacts, summarize,
)
from cg12_contacts_310k.sample_contacts import contact_counts


class TestWholeSlab(unittest.TestCase):
    def test_periodic_interchain_and_zero_contact_chain(self):
        # One pair across the z boundary at site 41 and another involving site 40.
        xyz = np.array([
            [[2, 0, 0], [7, 0, 0.2]],
            [[2, 0, 0.3], [7, 0, 149.9]],
            [[2, 0, 30], [7, 0, 30]],
        ])
        inter, common, intra, _, i, j = contact_counts(xyz, np.array([40, 41]))
        np.testing.assert_array_equal(inter, [2, 2, 0])
        np.testing.assert_array_equal(common, [1, 1, 0])
        np.testing.assert_array_equal(intra, [0, 0, 0])
        self.assertEqual(len(i), 2)
        np.testing.assert_array_equal(i, j)

    def test_intrachain_separation_and_shared_sites(self):
        xyz = np.zeros((1, 5, 3))
        _, _, intra, shared, _, _ = contact_counts(xyz, np.arange(40, 45))
        np.testing.assert_array_equal(intra, [3])
        np.testing.assert_array_equal(shared, [1])

    def test_normalization_and_block_sem(self):
        self.assertEqual(DIRECTED_PAIRS, 24_750_000)
        counts = np.repeat(np.arange(N_BLOCKS), N_FRAMES * N_CHAINS // N_BLOCKS)
        for intra, denominator in [(False, 99 * 100**2), (True, 4753)]:
            mean, percent, sem = pair_summary(counts, 100, intrachain=intra)
            self.assertEqual(mean, 2)
            self.assertAlmostEqual(percent, 200 / denominator)
            self.assertAlmostEqual(sem, 100 * np.sqrt(0.5) / denominator)

    def test_missing_sites_and_symmetric_ranking(self):
        delta = np.full((140, 140), np.nan)
        delta[40:, 40:] = 0
        delta[40:60, 95:] = delta[95:, 40:60] = -3
        delta[60:95, 60:95] = 2
        delta[95:, 95:] = -1
        self.assertTrue(np.isnan(site_contacts(delta)[:40]).all())
        self.assertAlmostEqual(site_contacts(delta)[40], -3 * 45 / 100)
        changes = region_means(delta)
        self.assertEqual(len(changes), 6)
        categories = np.tile(list("CPHAO"), 28)
        rows = list(class_differences(delta, changes, categories))
        self.assertEqual(len(rows), 75)
        self.assertEqual({r[:2] for r in rows},
                         {("N3", "CTD"), ("NAC", "NAC"), ("CTD", "CTD")})

    def test_reject_old_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(Path(tmp) / "1-140.npz", central_chain_count=[12])
            with self.assertRaisesRegex(ValueError, "rerun"):
                summarize(Path(tmp))
