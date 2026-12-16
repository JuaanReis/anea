from math import isfinite

def transform_output(Z_epsilon: float, gamma: float) -> float:
    if not isfinite(Z_epsilon) or not 0 <= Z_epsilon <= 1:
        raise ValueError("[TRANSFORM_OUTPUT] 'Z_epsilon' must be a finite number in the range [0, 1].")

    if not isfinite(gamma) or gamma <= 0:
        raise ValueError("[TRANSFORM_OUTPUT] 'gamma' must be a finite number greater than zero.")

    numerator = Z_epsilon ** gamma
    denominator = numerator + (1 - Z_epsilon) ** gamma

    return numerator / denominator
