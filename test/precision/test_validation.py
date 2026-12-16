import math
import unittest
from mathematic import (
    adaptive_weight, integrate_interaction, multiplicative_aggregate_evidence,
    normalize_evidence, pairwise_aggregate_evidence, sigmoid, stabilize_value,
    transform_output,
)

class TestInvalidInputs(unittest.TestCase):
    def assert_value_error(self, function, *args):
        with self.assertRaises(ValueError):
            function(*args)

    def test_adaptive_weight_validation(self):
        for weight in (0, -1, math.inf, math.nan): self.assert_value_error(adaptive_weight, weight, 1, .5, 1)
        for alpha in (-1, math.inf, math.nan): self.assert_value_error(adaptive_weight, 1, alpha, .5, 1)
        for p in (-.1, 1.1, math.inf, math.nan): self.assert_value_error(adaptive_weight, 1, 1, p, 1)
        for delta in (0, -1, math.inf, math.nan): self.assert_value_error(adaptive_weight, 1, 1, .5, delta)

    def test_remaining_functions_validate_ranges_and_finiteness(self):
        for args in ((-.1, 0, 1), (1.1, 0, 1), (0, -0.1, 1), (0, 1.1, 1), (0, 0, -1), (math.nan, 0, 1), (0, math.inf, 1)):
            self.assert_value_error(integrate_interaction, *args)
        for args in ((0, .5, .5), (-1, .5, .5), (math.inf, .5, .5), (1, -.1, .5), (1, 1.1, .5), (1, math.nan, .5), (1, .5, 0), (1, .5, 1)):
            self.assert_value_error(normalize_evidence, *args)
        for args in ((-0.1, 1), (1.1, 1), (math.nan, 1), (.5, 0), (.5, math.inf)):
            self.assert_value_error(transform_output, *args)
        for args in ((-.1, .1), (1.1, .1), (math.inf, .1), (.5, 0), (.5, .5), (.5, math.nan)):
            self.assert_value_error(stabilize_value, *args)

    def test_aggregation_validation(self):
        for function in (multiplicative_aggregate_evidence, pairwise_aggregate_evidence):
            self.assert_value_error(function, [.1], [])
            for invalid in (-.1, 1.1, math.inf, math.nan): self.assert_value_error(function, [invalid], [1])
            for invalid in (-1, math.inf, math.nan): self.assert_value_error(function, [.5], [invalid])
