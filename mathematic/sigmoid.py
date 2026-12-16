from math import exp

def sigmoid(x: float) -> float:
    if x >= 0:
        return 1 / (1 + exp(-x))

    exp_x = exp(x)
    return exp_x / (1 + exp_x)
