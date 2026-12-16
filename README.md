![ANEA Logo](./asset/Logotipo%20Futurista%20ANEA%20em%20Alto%20Contraste%20(1).png)

**ANEA (Adaptive Nonlinear Evidence Aggregation)** is a mathematical architecture designed to perform adaptive evaluation and aggregation of multiple numerical variables through a composition of nonlinear functions. Its model combines sigmoid normalization, dynamic weight adaptation, weighted aggregation, interaction modeling, and exponential and power transformations, producing a continuous and parameterizable output.

Its structure aims to overcome conventional aggregation approaches by considering not only the individual contribution of each variable but also the relationships between them within the evaluated set. This enables applications across different domains requiring the analysis and integration of multiple indicators.

## Summary
- [Mathematical Model](#mathematical-model)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Tests](#tests)
- [References](#references)

# Mathematical Model

ANEA consists of seven sequential mathematical stages, in which input values are progressively transformed, weighted, and integrated until a continuous output is obtained.

## 1. Sigmoid Normalization

Initially, each input variable \(v_i\) is processed through a sigmoid function, which normalizes values to the interval \([0,1]\).

The sigmoid function is defined as:

```math
\sigma(x)=\frac{1}{1+e^{-x}}
```

To preserve the boundaries of the original input, a normalized version of the function is used:

```math
p_i=
\frac{
\sigma(k(v_i-c))-\sigma(-kc)
}{
\sigma(k(1-c))-\sigma(-kc)
}
```

Where:

- \(v_i\): Original variable value.
- \(p_i\): Normalized value.
- \(k\): Sigmoid steepness parameter.
- \(c\): Transformation midpoint.

**Parameters:**

- `sigmoid_steepness = 5`
- `sigmoid_midpoint = 0.5`

The result of this stage is a set of normalized values:

```math
P=\{p_1,p_2,\ldots,p_n\}
```

## 2. Adaptive Weight Calculation

After normalization, the original weights are processed through a nonlinear adaptation mechanism.

This mechanism considers the normalized value of each variable, allowing its relative contribution to change according to its magnitude.

The equation is:

```math
q_i=w_i(1+\alpha p_i^\delta)
```

Where:

- \(w_i\): Original variable weight.
- \(p_i\): Normalized value.
- \(q_i\): Adapted weight.
- \(\alpha\): Adaptation coefficient.
- \(\delta\): Adaptation exponent.

**Parameters:**

- `adaptive_weight_coefficient = 0.5`
- `adaptation_exponent = 2`

The result is a set of adapted weights:

```math
Q=\{q_1,q_2,\ldots,q_n\}
```

## 3. Evidence Aggregation

The main aggregation mechanism uses an approach based on weighted logarithmic evidence.

Unlike the previous version, which employed direct multiplicative aggregation, the current implementation transforms each normalized value into an evidence measure through the natural logarithm.

First, individual evidence is calculated:

```math
e_i=-\ln(\max(1-p_i,\varepsilon_a))
```

Next, the evidence values are weighted by their corresponding adapted weights:

```math
E=\sum_{i=1}^{n}q_i e_i
```

The sum of adapted weights is defined as:

```math
W=\sum_{i=1}^{n}q_i
```

Finally, the aggregation is calculated as:

```math
A=1-\exp\left(-\frac{E}{W}\right)
```

Expanding the expression:

```math
A=1-\exp\left(
-\frac{
\sum_{i=1}^{n}q_i[-\ln(\max(1-p_i,\varepsilon_a))]
}{
\sum_{i=1}^{n}q_i
}
\right)
```

Where:

- \(A\): Main aggregation result.
- \(E\): Accumulated weighted evidence.
- \(W\): Sum of adapted weights.
- \(\varepsilon_a\): Numerical protection constant.

In the current implementation:

```math
\varepsilon_a=10^{-15}
```

This approach allows different levels of evidence to be combined into a single representation while considering the relative importance of each variable.

Normalization by the sum of weights keeps the aggregation scale independent of the absolute magnitude of the weights, provided that their sum is positive.

## 4. Interaction Modeling

In addition to the individual aggregation of evidence, ANEA incorporates an interaction component between the evaluated elements.

This component is represented by:

```math
I=\operatorname{calculate\_interaction}(P,Q)
```

Where:

- \(P\): Set of normalized values.
- \(Q\): Set of adapted weights.
- \(I\): Interaction modeling result.

The interaction component represents a complementary dimension to the main aggregation, allowing the model to consider relationships between the evaluated components.

## 5. Evidence Integration

After calculating the main aggregation and the interaction component, both are integrated through an exponential transformation:

```math
Z=1-(1-A)e^{-\lambda I}
```

Where:

- \(A\): Main aggregation.
- \(I\): Interaction component.
- \(\lambda\): Interaction coefficient.
- \(Z\): Integrated result.

**Parameter:**

- `interaction_coefficient = 0.5`

This operation incorporates the contribution of interactions into the main result through a nonlinear transformation.

## 6. Numerical Stabilization

To prevent numerical issues associated with interval boundaries, the integrated result undergoes a stabilization transformation:

```math
Z_{\varepsilon}=\varepsilon+(1-2\varepsilon)Z
```

Where:

- \(Z\): Integrated result.
- \(\varepsilon\): Stabilization constant.
- \(Z_{\varepsilon}\): Stabilized result.

**Parameter:**

- `stability_epsilon = 10^{-9}`

This transformation keeps the result within the interval:

```math
Z_{\varepsilon}\in[\varepsilon,1-\varepsilon]
```

This prevents values from being exactly equal to zero or one, improving the numerical stability of subsequent operations.

## 7. Nonlinear Output Transformation

In the final stage, the stabilized result undergoes a nonlinear power transformation:

```math
T=
\frac{
Z_{\varepsilon}^{\gamma}
}{
Z_{\varepsilon}^{\gamma}+
(1-Z_{\varepsilon})^{\gamma}
}
```

Where:

- \(Z_{\varepsilon}\): Stabilized result.
- \(\gamma\): Transformation exponent.
- \(T\): Final ANEA output.

**Parameter:**

- `output_exponent = 1.5`

This transformation modifies the output distribution, allowing its nonlinear response to be controlled without changing the previously calculated intermediate values.

---

## Complete Mathematical Pipeline

The complete mathematical architecture can be represented by the following sequence:

```math
V\longrightarrow P\longrightarrow Q\longrightarrow A\longrightarrow I\longrightarrow Z\longrightarrow Z_{\varepsilon}\longrightarrow T
```

| Symbol | Description |
|:---:|---|
| \(V\) | Input values |
| \(P\) | Normalized values |
| \(Q\) | Adapted weights |
| \(A\) | Main aggregation |
| \(I\) | Interaction component |
| \(Z\) | Integrated result |
| \(Z_{\varepsilon}\) | Stabilized result |
| \(T\) | Final output |

The final result is produced through the composition of all seven stages, each responsible for a specific transformation within the ANEA architecture.

## Requirements

- Python 3.11 or higher.
- No runtime dependencies beyond the Python standard library.

## Installation

From the project directory:

```powershell
python -m pip install .
```

## Usage

```python
from ANEA import anea

result = anea(values=[0.2, 0.8], weights=[1.0, 1.0])
print(result)
```

`values` must contain evidence values between 0 and 1. `weights` must have the same number of elements and contain positive weights.

Algorithm parameters are configured in `conf/parameters.toml`, under the `[parameters]` table.

## Tests

Run the test suite using:

```powershell
python -m unittest discover -s tests
```

The tests verify algorithmic consistency and the numerical stability of the implementation.

Example output:

```text
...................
-------------------

Ran 5 tests in 0.002s
OK
```

## References

- https://github.com/microprediction/mechanisms
- https://github.com/PoolingWorlds
- https://www.cs.toronto.edu/~fritz/absps/tr00-004.pdf
- https://en.wikipedia.org/wiki/Logistic_function
- https://en.wikipedia.org/wiki/Geometric_mean
- https://en.wikipedia.org/wiki/Noisy-OR
- https://en.wikipedia.org/wiki/Numerical_stability
- https://en.wikipedia.org/wiki/Opinion_pool
- https://en.wikipedia.org/wiki/Softmax_function