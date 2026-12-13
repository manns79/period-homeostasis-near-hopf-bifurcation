"""Checks for simulation-based continuation and the common fold endpoint."""

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from kim_forger_snf.continuation import add_lower_iph_continuation, locate_iph_fold, period_derivatives
from kim_forger_snf.period import compute_period


class FoldTests(unittest.TestCase):
    def test_locates_known_fold_of_a_period_surface(self):
        kd_fold, a_fold = 1.676e-4, 0.05186

        def period(kd, a):
            x = (a - a_fold) / 1e-3
            mu = (kd - kd_fold) / 1e-6
            return 4 + 1e-3 * (x**3 / 3 + mu * x)

        result = locate_iph_fold(period, kd_fold - 1e-6, a_fold + 4e-4)
        self.assertAlmostEqual(result["K_d"], kd_fold, delta=1e-11)
        self.assertAlmostEqual(result["A"], a_fold, delta=1e-8)
        # Independent sign check: the two stationary points exist only below.
        self.assertGreater(period_derivatives(period, kd_fold - 1e-8, a_fold + 2e-4)[0], 0)
        self.assertLess(period_derivatives(period, kd_fold - 1e-8, a_fold)[0], 0)
        self.assertGreater(period_derivatives(period, kd_fold + 1e-8, a_fold)[0], 0)

    def test_saved_fold_against_fresh_ode_integrations(self):
        data = Path(__file__).resolve().parents[1] / "data"
        metadata = json.loads((data / "iph_lower_continuation.json").read_text())
        fold = metadata["fold"]
        first, second = period_derivatives(compute_period, fold["K_d"], fold["A"], metadata["derivative_step"])
        self.assertLess(abs(first), 1e-5)
        self.assertLess(abs(second), 0.03)
        self.assertEqual([c["iph_count"] for c in metadata["validation_slices"]], [2, 0])


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.original = pd.DataFrame([
            dict(branch=1, K_d=0.000166, A=0.053, period=3.679),
            dict(branch=2, K_d=0.000166, A=0.094, period=3.645),
            dict(branch=3, K_d=0.000166, A=0.050, period=3.679),
        ])
        self.continued = pd.DataFrame([
            dict(branch=b, K_d=0.0001676, A=0.0518, period=3.678,
                 point_type="fold") for b in (1, 3)
        ])

    def test_extends_original_points_without_replacing_them(self):
        result = add_lower_iph_continuation(self.original, self.continued)
        pd.testing.assert_frame_equal(
            result[result.K_d == 0.000166].sort_values("branch").reset_index(drop=True),
            self.original,
        )
        self.assertEqual(len(result), 5)

    def test_rejects_a_gap_disguised_as_a_common_fold(self):
        self.continued.loc[1, "A"] += 1e-5
        with self.assertRaisesRegex(ValueError, "share one verified fold"):
            add_lower_iph_continuation(self.original, self.continued)

    def test_rejects_overwriting_the_original_endpoints(self):
        self.continued["K_d"] = 0.000166
        with self.assertRaisesRegex(ValueError, "only extend"):
            add_lower_iph_continuation(self.original, self.continued)


if __name__ == "__main__":
    unittest.main()
