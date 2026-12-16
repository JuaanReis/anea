import math
import unittest
from mathematic import (
    adaptive_weight, integrate_interaction, multiplicative_aggregate_evidence,
    normalize_evidence, pairwise_aggregate_evidence, sigmoid, stabilize_value,
    transform_output
)

class TestSigmoid(unittest.TestCase):
    def test_known_values_and_extreme_inputs(self):
        self.assertEqual(sigmoid(0.0), 0.5)
        self.assertAlmostEqual(sigmoid(1.0), 1 / (1 + math.exp(-1)), places=15)
        self.assertEqual(sigmoid(1000), 1.0)
        self.assertGreaterEqual(sigmoid(-1000), 0.0)
        self.assertLessEqual(sigmoid(-1000), 1.0)

    def test_monotonicity_over_dynamic_inputs(self):
        values = [-30, -10, -2, -0.1, 0, 0.1, 2, 10, 30]
        outputs = [sigmoid(value) for value in values]
        self.assertTrue(all(a < b for a, b in zip(outputs, outputs[1:])))
        for value in values:
            self.assertAlmostEqual(sigmoid(value) + sigmoid(-value), 1.0, places=15)

class TestNormalizationAndWeights(unittest.TestCase):
    def test_normalization_endpoints_and_range(self):
        for k in (0.01, 0.5, 5.0, 50.0, 1000.0):
            for c in (0.01, 0.25, 0.5, 0.9, 0.99):
                self.assertAlmostEqual(normalize_evidence(k, 0, c), 0.0, places=14)
                self.assertAlmostEqual(normalize_evidence(k, 1, c), 1.0, places=14)
                results = [normalize_evidence(k, x / 100, c) for x in range(101)]
                self.assertTrue(all(-1e-14 <= x <= 1 + 1e-14 for x in results))
                self.assertTrue(all(a <= b + 1e-14 for a, b in zip(results, results[1:])))

    def test_normalization_matches_formula_at_high_precision(self):
        for k, value, c in ((5, .2, .5), (2.75, .73, .31), (.2, .8, .9)):
            expected = (sigmoid(k * (value - c)) - sigmoid(-k * c)) / (sigmoid(k * (1 - c)) - sigmoid(-k * c))
            self.assertAlmostEqual(normalize_evidence(k, value, c), expected, places=15)

    def test_adaptive_weight_formula_and_dynamic_parameters(self):
        cases = ((1.5, 0, .2, 1), (2, .5, .4, 2), (.25, 2, .9, .5), (3, 10, 1, 4))
        for weight, alpha, p, delta in cases:
            self.assertAlmostEqual(adaptive_weight(weight, alpha, p, delta), weight * (1 + alpha * p**delta), places=14)
        self.assertEqual(adaptive_weight(2, 0, .7, 3), 2)
        self.assertEqual(adaptive_weight(2, 1, 0, 3), 2)
        self.assertGreater(adaptive_weight(2, 1, .8, 1), adaptive_weight(2, .5, .8, 1))
