import math
import unittest
from mathematic import (
    adaptive_weight, integrate_interaction, multiplicative_aggregate_evidence,
    normalize_evidence, pairwise_aggregate_evidence, sigmoid, stabilize_value,
    transform_output,
)

class TestAggregations(unittest.TestCase):
    def test_multiplicative_reference_and_edges(self):
        self.assertEqual(multiplicative_aggregate_evidence([], []), 0.0)
        self.assertEqual(multiplicative_aggregate_evidence([.2, .8], [0, 0]), 0.0)
        self.assertAlmostEqual(multiplicative_aggregate_evidence([.2], [7]), .2, places=14)
        values, weights = [.1, .4, .9], [1, 2, 3]
        mean_evidence = math.fsum(q * -math.log1p(-p) for p, q in zip(values, weights)) / math.fsum(weights)
        self.assertAlmostEqual(multiplicative_aggregate_evidence(values, weights), -math.expm1(-mean_evidence), places=14)

    def test_multiplicative_scaling_and_monotonicity(self):
        p, q = [.1, .4, .8], [1, 2, 3]
        baseline = multiplicative_aggregate_evidence(p, q)
        self.assertAlmostEqual(multiplicative_aggregate_evidence(p, [x * 17 for x in q]), baseline, places=15)
        changed = multiplicative_aggregate_evidence([.1, .5, .8], q)
        self.assertGreater(changed, baseline)
        self.assertGreaterEqual(multiplicative_aggregate_evidence([0, 0], [1, 1]), 0)
        self.assertLessEqual(multiplicative_aggregate_evidence([1, 1], [1, 1]), 1)

    def test_pairwise_reference_and_permutation_invariance(self):
        p, q = [.2, .7, .9], [1, 2, 4]
        numerator = math.fsum(q[i] * q[j] * p[i] * p[j] for i in range(3) for j in range(i + 1, 3))
        denominator = math.fsum(q[i] * q[j] for i in range(3) for j in range(i + 1, 3))
        expected = numerator / denominator
        self.assertAlmostEqual(pairwise_aggregate_evidence(p, q), expected, places=15)
        self.assertAlmostEqual(pairwise_aggregate_evidence(list(reversed(p)), list(reversed(q))), expected, places=15)
        self.assertEqual(pairwise_aggregate_evidence([.3], [5]), 0.0)
        self.assertEqual(pairwise_aggregate_evidence([.3, .8], [0, 0]), 0.0)

    def test_pairwise_dynamic_weights_and_monotonicity(self):
        p = [.2, .6, .9]
        first = pairwise_aggregate_evidence(p, [1, 1, 1])
        second = pairwise_aggregate_evidence(p, [1, 2, 1])
        self.assertNotEqual(first, second)
        self.assertGreater(pairwise_aggregate_evidence([.2, .7, .9], [1, 2, 3]), pairwise_aggregate_evidence([.1, .7, .9], [1, 2, 3]))
