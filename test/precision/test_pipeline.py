import math
import unittest
from mathematic import (
    adaptive_weight, integrate_interaction, multiplicative_aggregate_evidence,
    normalize_evidence, pairwise_aggregate_evidence, sigmoid, stabilize_value,
    transform_output,
)

class TestPipelineStages(unittest.TestCase):
    def test_interaction_integration_formula_and_bounds(self):
        for a in (0, .2, .8, 1):
            for interaction in (0, .25, 1):
                for coefficient in (0, .5, 10):
                    result = integrate_interaction(a, interaction, coefficient)
                    expected = 1 - (1 - a) * math.exp(-coefficient * interaction)
                    self.assertAlmostEqual(result, expected, places=15)
                    self.assertGreaterEqual(result + 1e-15, a)
                    self.assertLessEqual(result, 1 + 1e-15)
        self.assertEqual(integrate_interaction(.37, .9, 0), .37)

    def test_stabilization_endpoints_and_inversion(self):
        for epsilon in (1e-12, 1e-6, .01, .25, .499):
            self.assertEqual(stabilize_value(0, epsilon), epsilon)
            self.assertAlmostEqual(stabilize_value(1, epsilon), 1 - epsilon, places=15)
            for value in (0, .1, .5, .9, 1):
                stabilized = stabilize_value(value, epsilon)
                self.assertAlmostEqual((stabilized - epsilon) / (1 - 2 * epsilon), value, delta=5e-14)

    def test_output_transform_symmetry_and_parameter_dynamics(self):
        for gamma in (.1, .5, 1, 2, 10, 100):
            self.assertEqual(transform_output(0, gamma), 0)
            self.assertEqual(transform_output(1, gamma), 1)
            self.assertAlmostEqual(transform_output(.5, gamma), .5, places=15)
            for value in (.01, .2, .7, .99):
                self.assertAlmostEqual(transform_output(value, gamma) + transform_output(1 - value, gamma), 1, places=14)
            values = [transform_output(x / 100, gamma) for x in range(101)]
            self.assertTrue(all(a <= b for a, b in zip(values, values[1:])))
        self.assertGreater(transform_output(.7, 2), transform_output(.7, .5))
