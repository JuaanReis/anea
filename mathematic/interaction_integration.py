from math import exp, isfinite

def integrate_interaction(A: float, I: float, lambda_: float) -> float:
    if not isfinite(A) or A < 0 or A > 1:
        raise ValueError("[INTEGRATE_INTERACTION] The 'A' parameter must be in the range [0, 1].")

    if not isfinite(I) or I < 0 or I > 1:
        raise ValueError("[INTEGRATE_INTERACTION] The 'I' parameter must be in the range [0, 1].")
    
    if not isfinite(lambda_) or lambda_ < 0:
        raise ValueError("[INTEGRATE_INTERACTION] The 'lambda' parameter must be non-negative.")
    
    return 1 - (1 - A) * exp(-lambda_ * I)
