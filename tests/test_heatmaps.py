"""Numerical and data-integrity checks for the heatmap workflow.

Run with: python -m unittest discover -s tests -v
"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from kim_forger_snf.model import DEFAULT_INITIAL_CONDITION, rhs
from kim_forger_snf.observables import CycleObservables, ObservableSettings, compute_observables
from kim_forger_snf.period import PeriodSettings, compute_period
from kim_forger_snf.plotting import plot_observable_heatmap
from kim_forger_snf.scan import compare_iph_points, iph_branches_from_grid, load_observable_grid, scan_observables


def synthetic_grid():
    rows = []
    for i, kd in enumerate([1e-4, 1.1e-4, 1.2e-4]):
        for j, a in enumerate(np.linspace(0.04, 0.1, 21)):
            rows.append(dict(slice_index=i, A_index=j, K_d=kd, A=a,
                             period=4 + (a - 0.071)**2, amplitude_M=0.02,
                             status="ok"))
    return pd.DataFrame(rows)


class NumericalTests(unittest.TestCase):
    def test_period_matches_original_figure4_estimator(self):
        self.assertIs(ObservableSettings, PeriodSettings)
        for kd, a in [(1e-4, 0.03132), (1.5e-4, 0.0526), (2e-4, 0.08815), (2.66e-4, 0.081)]:
            with self.subTest(K_d=kd, A=a):
                result = compute_observables(kd, a)
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.t_final, 80)
                self.assertEqual(result.cycles_used, 1)
                self.assertAlmostEqual(result.period, compute_period(kd, a), delta=1e-10)

    def test_peak_to_peak_and_period_against_independent_dense_cycle(self):
        kd, a = 2.5e-4, 0.081
        measured = compute_observables(kd, a)
        self.assertEqual(measured.status, "ok")

        def event(t, y):
            return rhs(t, y, a, kd)[0]
        event.direction = -1
        reference = solve_ivp(
            lambda t, y: rhs(t, y, a, kd), (0, 80), DEFAULT_INITIAL_CONDITION,
            method="LSODA", rtol=1e-11, atol=1e-13, max_step=0.005,
            events=event, dense_output=True,
        )
        self.assertTrue(reference.success)
        maxima = reference.t_events[0]
        left, right = maxima[maxima >= 50][:2]
        values = reference.sol(np.linspace(left, right, 10001))[0]
        self.assertAlmostEqual(measured.cycle_start, left, delta=1e-6)
        self.assertAlmostEqual(measured.cycle_end, right, delta=1e-6)
        self.assertAlmostEqual(measured.period, right - left, delta=2e-6)
        self.assertAlmostEqual(measured.amplitude_M, np.ptp(values), delta=2e-7)
        self.assertAlmostEqual(measured.amplitude_M, measured.M_max - measured.M_min, places=12)

    def test_optional_averaging_matches_original_last_cycles(self):
        settings = PeriodSettings(periods_to_average=3)
        result = compute_observables(2.5e-4, 0.081, settings)
        self.assertEqual(result.cycles_used, 3)
        self.assertGreater(result.cycle_start, 60)
        self.assertAlmostEqual(result.period, compute_period(2.5e-4, 0.081, settings), delta=1e-10)

    def test_insufficient_extrema_have_no_observables(self):
        result = compute_observables(2.66e-4, 0.081, PeriodSettings(t_end=50))
        self.assertEqual(result.status, "insufficient_extrema")
        self.assertTrue(np.isnan(result.period))
        self.assertTrue(np.isnan(result.amplitude_M))

    def test_settings_validation(self):
        with self.assertRaises(ValueError):
            compute_observables(0, 0.08)
        with self.assertRaises(ValueError):
            compute_observables(1e-4, 0.08, PeriodSettings(periods_to_average=0))


class CacheTests(unittest.TestCase):
    def test_resume_and_settings_mismatch(self):
        result = CycleObservables(period=4, amplitude_M=0.02, M_max=0.03,
                                  M_min=0.01, status="ok", t_final=80)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grid.csv"
            with patch("kim_forger_snf.scan.compute_observables", return_value=result) as compute:
                first = scan_observables([1e-4, 2e-4], n_A=3, cache_path=path)
                self.assertEqual(compute.call_count, 6)
                # Simulate interruption after the first completed slice.
                first[first.slice_index == 0].to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, "Incomplete grid cache"):
                    load_observable_grid(path)
                compute.reset_mock()
                resumed = scan_observables([1e-4, 2e-4], n_A=3, cache_path=path)
                self.assertEqual(compute.call_count, 3)
                np.testing.assert_allclose(resumed.A, first.A)
                self.assertEqual(len(load_observable_grid(path)), 6)
                compute.reset_mock()
                scan_observables([1e-4, 2e-4], n_A=3, cache_path=path)
                compute.assert_not_called()
                with self.assertRaisesRegex(ValueError, "settings or numerical source changed"):
                    scan_observables([1e-4, 2e-4], n_A=3, cache_path=path,
                                     settings=replace(ObservableSettings(), max_step=0.05))

    def test_rejects_previous_convergence_based_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grid.csv"
            path.with_suffix(".json").write_text(json.dumps({"schema_version": 1}))
            with self.assertRaisesRegex(ValueError, "fixed-transient cache"):
                load_observable_grid(path)


class BranchAndPlotTests(unittest.TestCase):
    def test_iph_recovers_known_stationary_point(self):
        iph = iph_branches_from_grid(synthetic_grid())
        self.assertEqual(len(iph), 3)
        self.assertEqual(iph.branch.nunique(), 1)
        np.testing.assert_allclose(iph.A, 0.071, atol=1e-12)

    def test_iph_does_not_bridge_failed_points_or_slices(self):
        grid = synthetic_grid()
        grid.loc[grid.slice_index == 1, "status"] = "integration_failed"
        iph = iph_branches_from_grid(grid)
        self.assertEqual(len(iph), 2)
        self.assertEqual(iph.branch.nunique(), 2)
        grid = synthetic_grid()
        grid.loc[grid.A.between(0.067, 0.076), "status"] = "integration_failed"
        self.assertTrue(iph_branches_from_grid(grid).empty)
        grid = synthetic_grid()
        grid = grid[~grid.A.between(0.067, 0.076)]
        self.assertTrue(iph_branches_from_grid(grid).empty)

    def test_comparison_retains_missing_points(self):
        iph = iph_branches_from_grid(synthetic_grid())
        comparison = compare_iph_points(iph.iloc[:1], iph)
        self.assertEqual(comparison.new_count.tolist(), [1, 0, 0])
        self.assertEqual(comparison.reference_count.tolist(), [1, 1, 1])
        self.assertTrue(np.isnan(comparison.max_nearest_A_distance.iloc[-1]))

    def test_mesh_masks_failures_and_has_boundary_clip(self):
        grid = synthetic_grid()
        grid.loc[3, "status"] = "integration_failed"
        fig, ax = plt.subplots()
        mesh = plot_observable_heatmap(ax, grid, iph_branches_from_grid(grid), observable="amplitude_M")
        self.assertEqual(np.ma.getmaskarray(mesh.get_array()).sum(), 1)
        self.assertIsNotNone(mesh.get_clip_path())
        coordinates = mesh.get_coordinates()
        self.assertGreaterEqual(coordinates[..., 0].min(), grid.K_d.min())
        self.assertLessEqual(coordinates[..., 0].max(), grid.K_d.max())
        self.assertIn(r"$\mathcal{S}$", ax.get_legend_handles_labels()[1])
        fig.canvas.draw()
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
