"""General propagation of uncertainty: first order, weighted mean, Monte Carlo."""

import math
import warnings
from collections.abc import Callable, Sequence

import numpy as np

from scientificlab.constants import get_constant
from scientificlab.uncertainty.measure import Measure
from scientificlab.utils.exceptions import (
    ApproximationWarning,
    InvalidInputError,
)

_SMALL_RELATIVE_ERROR = 0.3
_CBRT_EPS = float(np.finfo(float).eps ** (1.0 / 3.0))


def _check_measures(measures: tuple[Measure, ...]) -> None:
    if not measures:
        raise InvalidInputError("Provide at least one Measure.")
    for m in measures:
        if not isinstance(m, Measure):
            raise InvalidInputError(f"Expected Measure arguments, got {m!r}.")


def _call(func: Callable[..., float], values: Sequence[float]) -> float:
    try:
        result = func(*values)
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        raise InvalidInputError(
            f"func is not defined at {list(values)!r}: {error}"
        ) from error
    try:
        number = float(result)
    except (TypeError, ValueError) as error:
        raise InvalidInputError("func must return a real number.") from error
    if not math.isfinite(number):
        raise InvalidInputError(f"func returned a non-finite value ({result!r}).")
    return number


def partial_derivatives(
    func: Callable[..., float], *measures: Measure
) -> tuple[float, ...]:
    """Numerical partial derivatives of ``func`` at the measures' values.

    Central differences with step ``cbrt(eps) * scale`` (``scale`` = the larger of
    ``abs(value)`` and ``error``, or 1 if both are 0): relative accuracy about
    1e-9 for smooth functions.

    Raises:
        InvalidInputError: If ``func`` raises ``ValueError``/``ZeroDivisionError``
            or returns a non-finite value near the point.
    """
    _check_measures(measures)
    values = [m.value for m in measures]
    derivatives = []
    for i, m in enumerate(measures):
        scale = max(abs(m.value), m.error) or 1.0
        h = _CBRT_EPS * scale
        up = list(values)
        down = list(values)
        up[i] += h
        down[i] -= h
        try:
            derivatives.append((_call(func, up) - _call(func, down)) / (2.0 * h))
        except (ValueError, ZeroDivisionError, OverflowError) as error:
            raise InvalidInputError(
                f"func is not defined around argument {i} ({m.value!r}): {error}"
            ) from error
    return tuple(derivatives)


def propagate(func: Callable[..., float], *measures: Measure) -> Measure:
    """First-order propagation of independent uncertainties through ``func``.

    ``sigma_f^2 = sum((df/dx_i * sigma_i)^2)`` with numerical derivatives. Each
    argument is independent; if a physical quantity appears in several arguments,
    pass it once and reuse it inside ``func``.

    Args:
        func: A function of as many floats as there are measures. It must use
            real-number math (``math`` module or NumPy scalars).
        *measures: The uncertain inputs.

    Raises:
        InvalidInputError: Invalid arguments, or ``func`` undefined near the point.

    Warns:
        ApproximationWarning: If a relative error exceeds 30 %: the first-order
            result is then unreliable; compare with :func:`monte_carlo`.
    """
    _check_measures(measures)
    for m in measures:
        if m.value != 0.0 and m.error / abs(m.value) > _SMALL_RELATIVE_ERROR:
            warnings.warn(
                "A relative uncertainty exceeds 30 %: first-order propagation may be "
                "inaccurate (compare with monte_carlo).",
                ApproximationWarning,
                stacklevel=2,
            )
            break
    value = _call(func, [m.value for m in measures])
    slopes = partial_derivatives(func, *measures)
    error = math.sqrt(
        sum((s * m.error) ** 2 for s, m in zip(slopes, measures, strict=True))
    )
    return Measure(value, error)


def monte_carlo(
    func: Callable[..., float],
    *measures: Measure,
    samples: int = 100_000,
    seed: int | None = None,
) -> Measure:
    """Propagate by sampling: normal inputs, mean and standard deviation of output.

    Unlike :func:`propagate` this captures non-linearity, but the answer has a
    statistical error of about ``1/sqrt(2*samples)`` (relative, on the
    uncertainty) and assumes **independent normal** inputs. ``func`` is called
    with NumPy arrays and must be vectorised (use ``numpy`` functions).

    Args:
        func: Vectorised function of the measures.
        *measures: The uncertain inputs.
        samples: Number of draws (>= 1000).
        seed: Seed for reproducible results.

    Raises:
        InvalidInputError: Invalid arguments or non-finite outputs.
    """
    _check_measures(measures)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1000:
        raise InvalidInputError("samples must be an integer >= 1000.")
    rng = np.random.default_rng(seed)
    draws = [rng.normal(m.value, m.error, samples) for m in measures]
    out = np.asarray(func(*draws), dtype=float)
    if out.shape != (samples,):
        raise InvalidInputError("func must return one value per sample (vectorise it).")
    if not np.all(np.isfinite(out)):
        raise InvalidInputError(
            "func returned non-finite values for some samples (a domain error "
            "inside the uncertainty range?)."
        )
    return Measure(float(np.mean(out)), float(np.std(out, ddof=1)))


def weighted_mean(measures: Sequence[Measure]) -> Measure:
    """Inverse-variance weighted mean of independent measurements of one quantity.

    ``mean = sum(x_i / s_i^2) / sum(1 / s_i^2)``, ``error = 1 / sqrt(sum(1/s_i^2))``.
    Use :meth:`Measure.is_compatible_with` first to check that the measurements
    are consistent. A measure with ``error = 0`` is exact and would dominate: it is
    rejected.

    Raises:
        InvalidInputError: Empty input, non-Measure items, or a zero error.
    """
    items = tuple(measures)
    _check_measures(items)
    if any(m.error == 0.0 for m in items):
        raise InvalidInputError("weighted_mean needs every error to be > 0.")
    weights = np.array([1.0 / m.error**2 for m in items])
    values = np.array([m.value for m in items])
    return Measure(
        float(np.sum(weights * values) / np.sum(weights)),
        float(1.0 / math.sqrt(float(np.sum(weights)))),
    )


def from_constant(identifier: str) -> Measure:
    """A physical constant as a :class:`Measure` (CODATA standard uncertainty).

    Exact constants (SI 2019) have ``error = 0``.

    Raises:
        InvalidInputError: Unknown or ambiguous constant.
    """
    constant = get_constant(identifier)
    return Measure(constant.value, constant.uncertainty)


def sqrt(x: Measure) -> Measure:
    """Square root of a measure.

    ``error = dx / (2 * sqrt(x))``; the value must be positive when ``error > 0``.
    """
    if x.value < 0.0 or (x.value == 0.0 and x.error > 0.0):
        raise InvalidInputError("sqrt needs a positive value (or an exact 0).")
    root = math.sqrt(x.value)
    return Measure(root, x.error / (2.0 * root) if root > 0.0 else 0.0)


def exp(x: Measure) -> Measure:
    """Exponential of a measure.

    ``error = exp(value) * dx``.
    """
    try:
        value = math.exp(x.value)
    except OverflowError as error:
        raise InvalidInputError("exp overflows for this value.") from error
    return Measure(value, value * x.error)


def log(x: Measure) -> Measure:
    """Natural logarithm of a measure: ``error = dx / x``. Value must be > 0."""
    if x.value <= 0.0:
        raise InvalidInputError("log needs a strictly positive value.")
    return Measure(math.log(x.value), x.error / x.value)


def sin(x: Measure) -> Measure:
    """Sine of a measure (radians): ``error = |cos(x)| * dx``."""
    return Measure(math.sin(x.value), abs(math.cos(x.value)) * x.error)


def cos(x: Measure) -> Measure:
    """Cosine of a measure (radians): ``error = |sin(x)| * dx``."""
    return Measure(math.cos(x.value), abs(math.sin(x.value)) * x.error)
