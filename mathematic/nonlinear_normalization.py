from math import isfinite
from .sigmoid import sigmoid

def normalize_evidence(k: float, value: float, c: float) -> float:
    if not isfinite(k) or k <= 0:
        raise ValueError("[NORMALIZE_EVIDENCE] The steepness parameter 'k' must be greater than zero.")

    if not isfinite(value) or value < 0 or value > 1:
        raise ValueError("[NORMALIZE_EVIDENCE] The 'value' parameter must be in the range [0, 1].")

    if not isfinite(c) or c <= 0 or c >= 1:
        raise ValueError("[NORMALIZE_EVIDENCE] The 'c' parameter must be in the range (0, 1).")

    f = sigmoid(k * (value - c)) - sigmoid(-k * c)
    g = sigmoid(k * (1 - c)) - sigmoid(-k * c)
    return f / g
