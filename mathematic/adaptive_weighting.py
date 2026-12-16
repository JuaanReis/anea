from math import isfinite

def adaptive_weight(weight: float, alpha: float, p: float, delta: float) -> float:
    if not isfinite(weight) or weight <= 0:
        raise ValueError("[ADAPTIVE_WEIGHT] The 'weight' parameter must be a finite number greater than zero.")

    if not isfinite(alpha) or alpha < 0:
        raise ValueError("[ADAPTIVE_WEIGHT] The 'alpha' parameter must be a finite non-negative number.")

    if not isfinite(p) or p < 0 or p > 1:
        raise ValueError("[ADAPTIVE_WEIGHT] The 'p' parameter must be in the range [0, 1].")

    if not isfinite(delta) or delta <= 0:
        raise ValueError("[ADAPTIVE_WEIGHT] The 'delta' parameter must be a finite number greater than zero.")

    return weight * (1 + alpha * p**delta)
