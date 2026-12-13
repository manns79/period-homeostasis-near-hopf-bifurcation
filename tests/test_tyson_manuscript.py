"""Numerical checks at the parameter values used in manuscript Figure 6."""
import unittest

import numpy as np

from tyson.global_cycles import audit_return, seed_cycle
from tyson.hopf import coefficients
from tyson.manuscript import PARAMETERS, load_dataset, regenerate_iph, regenerate_slice
from tyson.model import derivatives, first_derivatives, functions, jacobian, rhs


class ManuscriptTests(unittest.TestCase):
    def test_model_derivatives_against_finite_differences(self):
        for x in (.09, .2, .6):
            h = 2e-5
            values = [np.array(functions(x+j*h, PARAMETERS)) for j in (-2, -1, 0, 1, 2)]
            first = (values[0]-8*values[1]+8*values[3]-values[4])/(12*h)
            second = (-values[0]+16*values[1]-30*values[2]+16*values[3]-values[4])/(12*h*h)
            analytic = derivatives(x, PARAMETERS)
            np.testing.assert_allclose(analytic[:, 1], first, rtol=1e-8, atol=1e-9)
            np.testing.assert_allclose(analytic[:, 2], second, rtol=2e-5, atol=2e-6)
            np.testing.assert_allclose(analytic[:, 1], first_derivatives(x, PARAMETERS), rtol=1e-13)

    def test_hopf_curve_conditions_and_criticality(self):
        for window in ('small', 'large'):
            frames, settings = load_dataset(window=window)
            self.assertEqual(settings['parameters']['km'], .1)
            self.assertEqual(settings['parameters']['jp'], .05)
            hopf = frames['hopf_curve']
            for row in hopf.iloc[np.linspace(0, len(hopf)-1, 15, dtype=int)].itertuples():
                h = coefficients(row.protein, PARAMETERS)
                state = [h['M'], row.protein]
                matrix = jacobian(state, h['vp'], h['k1'], PARAMETERS)
                np.testing.assert_allclose(rhs(0, state, h['vp'], h['k1'], PARAMETERS), 0, atol=1e-12)
                self.assertAlmostEqual(np.trace(matrix), 0, delta=1e-12)
                self.assertGreater(np.linalg.det(matrix), 0)
                self.assertLess(h['lyapunov1'], 0)
                self.assertAlmostEqual(h['lyapunov1'], row.lyapunov1, delta=1e-9)

    def test_grid_recomputation_at_three_sampled_parameters(self):
        frames, _ = load_dataset()
        saved = frames['oscillation_grid']
        saved = saved[np.isclose(saved.vp, .05)].sort_values('index').iloc[[10, 30, 50]]
        fresh = regenerate_slice(.05, saved.fraction.to_numpy())
        for original, new in zip(saved.itertuples(), fresh):
            self.assertAlmostEqual(new['period'], original.period, delta=2e-5)
            self.assertAlmostEqual(new['amplitude_M'], original.amplitude_M, delta=2e-5)

    def test_manuscript_iph_example_and_independent_orbit_return(self):
        frames, _ = load_dataset()
        saved = frames['iph_curves']
        row = saved[(saved.branch == 'hopf_connected') & np.isclose(saved.vp, .05)].iloc[0]
        fresh = regenerate_iph(.05, row.k1, 'hopf_connected')
        self.assertAlmostEqual(fresh['k1'], 4.0715, delta=5e-5)
        self.assertAlmostEqual(fresh['period'], 23.93, delta=.01)
        self.assertAlmostEqual(fresh['amplitude_M'], 1.7, delta=.05)
        self.assertLess(abs(fresh['derivative_k1']), 2e-5)
        orbit = seed_cycle(.05, fresh['k1'], PARAMETERS, 1e-9)
        self.assertLess(audit_return(orbit, PARAMETERS)['relative_return_residual'], 1e-6)

    def test_iph_regeneration_with_resampled_seed_and_large_cycle(self):
        # These seeds previously exhausted the BVP mesh. Round-trip the
        # initial guesses as in a freshly written regeneration dataset.
        for window, vp, branch in [
            ('small', .0359045188970503, 'hopf_connected'),
            ('large', .54, 'interior_minimum'),
        ]:
            with self.subTest(vp=vp):
                frames, _ = load_dataset(window=window)
                points = frames['iph_curves']
                row = points[(points.branch == branch) & np.isclose(points.vp, vp)].iloc[0]
                fresh = regenerate_iph(float(format(row.vp, '.16g')),
                                       float(format(row.k1, '.16g')), branch)
                self.assertAlmostEqual(fresh['k1'], row.k1, delta=2e-7)
                self.assertAlmostEqual(fresh['period'], row.period, delta=2e-6)
                self.assertLess(abs(fresh['derivative_k1']), 2e-5)
                self.assertLess(fresh['relative_return_residual'], 1e-6)


if __name__ == '__main__':
    unittest.main()
