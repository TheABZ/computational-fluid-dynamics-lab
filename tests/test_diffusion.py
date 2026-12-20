import unittest

import numpy as np

from cfdlab.diffusion import sine_mode, solve, stability_trace
from cfdlab.experiments import benchmark, convergence, errors


class SolverTests(unittest.TestCase):
    def test_single_step_pulse_on_rod(self):
        result = solve([0, 0, 1, 0, 0], 0.025)
        self.assertEqual(result.steps, 1)
        np.testing.assert_allclose(result.field, [0, 0.4, 0.2, 0.4, 0])

    def test_rectangular_grid_has_distinct_axis_weights(self):
        pulse = np.zeros((5, 7))
        pulse[2, 3] = 1
        result = solve(pulse, 0.005)
        self.assertEqual(result.steps, 1)
        self.assertAlmostEqual(result.field[2, 3], 0.48)
        self.assertAlmostEqual(result.field[2, 4], 0.18)
        self.assertAlmostEqual(result.field[1, 3], 0.08)

    def test_final_time_and_diffusivity(self):
        u = sine_mode(20, 1)
        a = solve(u, 0.0371, alpha=0.5)
        b = solve(u, 0.01855)
        self.assertAlmostEqual(a.dt * a.steps, 0.0371)
        self.assertLessEqual(a.fourier_sum, 0.4 + 1e-14)
        np.testing.assert_allclose(a.field, b.field)

    def test_zero_duration_and_no_mutation(self):
        u = sine_mode(8, 2)
        before = u.copy()
        result = solve(u, 0)
        self.assertEqual(result.steps, 0)
        self.assertFalse(np.shares_memory(result.field, u))
        np.testing.assert_array_equal(before, result.field)
        solve(u, 0.1)
        np.testing.assert_array_equal(before, u)

    def test_boundaries_and_maximum_principle(self):
        u = np.zeros((13, 13))
        u[1:-1, 1:-1] = np.random.default_rng(12).random((11, 11))
        field = solve(u, 0.03125, fourier_sum=0.5).field
        np.testing.assert_array_equal(field[[0, -1]], 0)
        np.testing.assert_array_equal(field[:, [0, -1]], 0)
        self.assertGreaterEqual(field.min(), 0)
        self.assertLessEqual(field.max(), u.max())

    def test_invalid_parameters(self):
        for kwargs in ({"fourier_sum": 0.51}, {"fourier_sum": 0},
                       {"alpha": -1}, {"alpha": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                solve([0, 1, 0], 0.1, **kwargs)
        with self.assertRaises(ValueError):
            solve([0, 1, 0], -0.1)

    def test_invalid_data(self):
        for u in ([0, 0], [1, 2, 0], [0, np.nan, 0],
                  np.zeros((4, 4, 4)), np.ones((5, 6))):
            with self.assertRaises(ValueError):
                solve(u, 0.01)

    def test_exact_decay_at_centre(self):
        for dim in (1, 2):
            _, result, exact = benchmark(dim)
            self.assertAlmostEqual(exact[(32,) * dim], np.exp(-dim * np.pi**2 * 0.05))
            l2, peak = errors(result.field, exact)
            self.assertLess(l2, 0.00007)
            self.assertLess(peak, 0.00012)

    def test_second_harmonic(self):
        x = np.linspace(0, 1, 65)
        u = np.sin(2 * np.pi * x)
        exact = u * np.exp(-4 * np.pi**2 * 0.01)
        np.testing.assert_allclose(solve(u, 0.01).field, exact, atol=0.0004)

    def test_observed_order(self):
        rows = list(convergence())
        self.assertEqual(len(rows), 8)
        for row in rows:
            if row[-1] != "":
                self.assertAlmostEqual(row[-1], 2, delta=0.02)

    def test_amplification_factor_and_stability(self):
        for dim in (1, 2):
            for s in (0.4, 0.6):
                measured, predicted = stability_trace(dim, s)
                np.testing.assert_allclose(measured, predicted, rtol=1e-10, atol=1e-14)
                if s < 0.5:
                    self.assertLess(measured[-1], 1e-8)
                else:
                    self.assertGreater(measured[-1], 1e5)
