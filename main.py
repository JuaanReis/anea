from .conf import parameters
from .mathematic import (
    adaptive_weight,
    integrate_interaction,
    multiplicative_aggregate_evidence,
    normalize_evidence,
    pairwise_aggregate_evidence,
    stabilize_value,
    transform_output,
)

def anea(values: list[float], weights: list[float]) -> float:
    """
    *Adaptive Nonlinear Evidence Aggregation (ANEA) function.*                
    This function aggregates a list of evidence values using corresponding weights, applying a series of nonlinear transformations and interactions to produce a single aggregated result.

    Args:
        values (list[float]): A list of evidence values to be aggregated. [0<values<1]
        weights (list[float]): A list of weights corresponding to the evidence values. [0 < weights]

    Returns:
        float: The aggregated result after applying the ANEA function. [0<result<1]

    Raises:
        ValueError: If the lengths of 'values' and 'weights' do not match.
    """
    
    if len(values) != len(weights):
        raise ValueError("'values' and 'weights' must have the same length")

    normalized = [
        normalize_evidence(
            parameters["sigmoid_steepness"],
            value,
            parameters["sigmoid_midpoint"],
        )
        for value in values
    ]

    adaptive_weights = [
        adaptive_weight(
            weight,
            parameters["adaptive_weight_coefficient"],
            evidence,
            parameters["adaptation_exponent"],
        )
        for weight, evidence in zip(weights, normalized)
    ]

    aggregation = multiplicative_aggregate_evidence(normalized, adaptive_weights)
    interaction = pairwise_aggregate_evidence(normalized, adaptive_weights)
    adjusted = integrate_interaction(
        aggregation,
        interaction,
        parameters["interaction_coefficient"],
    )
    stabilized = stabilize_value(adjusted, parameters["stability_epsilon"])
    result = transform_output(stabilized, parameters["output_exponent"])

    return result
