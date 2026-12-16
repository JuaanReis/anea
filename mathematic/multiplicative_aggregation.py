from math import exp, fsum, isfinite, log

def aggregate_evidence(p: list[float], q: list[float]) -> float:
    if len(p) != len(q):
        raise ValueError("[AGGREGATE_EVIDENCE] The lengths of 'p' and 'q' must be equal.")

    if not p:
        return 0.0

    if any(not isfinite(pi) or not 0.0 <= pi <= 1.0 for pi in p):
        raise ValueError("[AGGREGATE_EVIDENCE] 'p' values must be between 0 and 1.")

    if any(not isfinite(qi) or qi < 0.0 for qi in q):
        raise ValueError("[AGGREGATE_EVIDENCE] 'q' values must be non-negative.")

    weight_sum = fsum(q)

    if weight_sum == 0.0:
        return 0.0

    epsilon = 1e-15

    evidence_sum = fsum(
        qi * -log(max(1.0 - pi, epsilon))
        for pi, qi in zip(p, q)
    )

    return -exp(-evidence_sum / weight_sum) + 1.0
