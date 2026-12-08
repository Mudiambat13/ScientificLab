# Measurement uncertainty

`scientificlab.uncertainty` carries a value together with its **standard
uncertainty** (one standard deviation, as in the GUM, JCGM 100:2008).

```python
import math

from scientificlab.uncertainty import Measure, propagate

x = Measure(10.0, 0.3)
y = Measure(5.0, 0.4)
print(x + y)  # 15.00 ± 0.50
print(x * y)  # 50.0 ± 4.3
print(x / y)  # 2.00 ± 0.17
print(x**2)  # 100.0 ± 6.0

# Pendulum: g = 4 pi^2 L / T^2
length, period = Measure(1.000, 0.002), Measure(2.007, 0.005)
g = 4 * math.pi**2 * length / period**2
print(g)  # 9.801 ± 0.053
print(
    propagate(lambda l_, t_: 4 * math.pi**2 * l_ / t_**2, length, period)
)  # 9.801 ± 0.053
print(g.is_compatible_with(Measure(9.80665), coverage=2))  # True
```

## What is assumed

* Operators and `propagate` use **first-order** propagation and assume the inputs
  are **independent**. Correlations are not tracked: `x - x` gives
  `0.00 ± 0.42`, not `0 ± 0`. When a quantity appears several times in a formula,
  pass it once to `propagate`, which differentiates the whole formula
  (`propagate(lambda a: a - a, x)` is exactly `0.0 ± 0`).
* First order is accurate for small relative uncertainties. `propagate` warns
  (`ApproximationWarning`) when one exceeds 30 %.
* `monte_carlo` samples independent normal inputs and captures non-linearity.

```python
from scientificlab.uncertainty import Measure, monte_carlo, propagate, weighted_mean

x = Measure(1.0, 0.5)  # 50 % relative uncertainty: first order is off
sampled = monte_carlo(lambda a: a**2, x, samples=200_000, seed=1)
print(round(sampled.value, 2), round(sampled.error, 2))  # 1.25 1.06

# Combine independent measurements of the same quantity (inverse-variance weights)
print(weighted_mean([Measure(10.0, 1.0), Measure(12.0, 2.0)]))  # 10.40 ± 0.89
```

## Constants and elementary functions

`from_constant("G")` returns a `Measure` with the CODATA standard uncertainty
(`0` for exact constants), and `sqrt`, `exp`, `log`, `sin`, `cos` propagate
through elementary functions with domain checks (`log` of a non-positive value
raises `InvalidInputError`).

```python
from scientificlab.uncertainty import from_constant

print(from_constant("G"))  # (6.67430 ± 0.00015)e-11
```
