from itertools import combinations
from math import isfinite

def aggregate_evidence(p: list[float], q: list[float]) -> float:
    if len(p) != len(q):
        raise ValueError("[PAIRWISE_INTERACTION] The lengths of 'p' and 'q' must be equal.")

    if any(not isfinite(pi) or not 0.0 <= pi <= 1.0 for pi in p):
        raise ValueError("[PAIRWISE_INTERACTION] 'p' values must be finite and between 0 and 1.")

    if any(not isfinite(qi) or qi < 0.0 for qi in q):
        raise ValueError("[PAIRWISE_INTERACTION] 'q' values must be finite and non-negative.")

    numerator = 0.0
    denominator = 0.0

    for i, j in combinations(range(len(p)), 2):
        weight = q[i] * q[j]
        numerator += weight * p[i] * p[j]
        denominator += weight

    return numerator / denominator if denominator else 0.0
