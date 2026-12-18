"""Numerical checks that run without the companion trajectories."""

import unittest

import numpy as np

from aa04_conformation.secondary_structure import block_sem
from cg08_model_assembly.trajectory import neighbors, whole
from cg11_msd_diffusion.msd import diffusion, msd


class TestMethods(unittest.TestCase):
    def test_window(self):
        time = np.arange(401)
        summary, blocks = block_sem(time, time, 100, 400)
        self.assertEqual(summary["n_frames"], 301)
        self.assertEqual([b["n_frames"] for b in blocks], [50] * 5 + [51])
        self.assertAlmostEqual(summary["mean"], 250)

    def test_minimum_image(self):
        xyz = np.array(
            [[[9.8, 2.0, 0.0], [0.1, 2.0, 0.0]], [[0.5, 2.0, 0.0], [1.2, 2.0, 0.0]]]
        )
        box = np.array([10.0, 10.0, 10.0])
        np.testing.assert_allclose(whole(xyz, box)[0, :, 0], [9.8, 10.1])
        pairs, i, j = neighbors(xyz, box)
        self.assertEqual(len(pairs[i != j]), 2)

    def test_msd(self):
        xyz = np.zeros((16, 2, 3))
        xyz[:, :, 1] = np.arange(16)[:, None]
        np.testing.assert_allclose(msd(xyz), np.arange(16) ** 2, atol=1e-9)
        for interval in [0.5, 1.0]:
            t = np.arange(16) * interval
            d, intercept, r2 = diffusion(
                6 * 0.125 * t + 0.1, 0, t[-1], interval_ns=interval
            )
            np.testing.assert_allclose([d, intercept, r2], [0.125, 0.1, 1.0])


if __name__ == "__main__":
    unittest.main()
