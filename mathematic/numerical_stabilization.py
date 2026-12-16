from math import isfinite

def stabilize_value(Z: float, epsilon: float) -> float:
    if not isfinite(Z) or not 0 <= Z <= 1:
        raise ValueError("[STABILIZE_VALUE] 'Z' must be a finite number in the range [0, 1].")

    if not isfinite(epsilon) or not 0 < epsilon < 0.5:
        raise ValueError("[STABILIZE_VALUE] 'epsilon' must be a finite number in the range (0, 0.5).")

    return epsilon + (1 - 2 * epsilon) * Z
