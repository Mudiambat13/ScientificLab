"""A measured value with its standard uncertainty, and first-order propagation.

``Measure(value, error)`` follows the GUM convention (JCGM 100:2008): ``error``
is the **standard uncertainty** (one standard deviation), always >= 0.

Operators (``+ - * / **``) propagate uncertainty to first order and assume that
the operands are **independent**. Correlations are not tracked, so
``x - x`` is *not* 0 +/- 0 but ``0 +/- sqrt(2) * error``; write ``0 * x`` or
simplify the formula by hand when a quantity appears twice, or use
:func:`scientificlab.uncertainty.propagate` on the whole formula (it treats each
distinct argument once). First-order propagation is accurate when the relative
uncertainties are small (a few percent) and the function is smooth around the
value; :func:`scientificlab.uncertainty.monte_carlo` checks that assumption.
"""

import math
from dataclasses import dataclass
from numbers import Real

from scientificlab.utils.exceptions import InvalidInputError
from scientificlab.utils.validation import require_finite, require_non_negative


@dataclass(frozen=True)
class Measure:
    """A value with its standard uncertainty (independent from other measures).

    Attributes:
        value: Best estimate, in the unit of the measurement.
        error: Standard uncertainty (same unit), ``>= 0``. ``0`` means exact.
    """

    value: float
    error: float = 0.0

    def __post_init__(self) -> None:
        """Validate that both numbers are finite and ``error >= 0``."""
        object.__setattr__(self, "value", require_finite(self.value, "value"))
        object.__setattr__(self, "error", require_non_negative(self.error, "error"))

    @property
    def relative_error(self) -> float:
        """``error / abs(value)``.

        Raises:
            InvalidInputError: If ``value`` is 0 (relative error undefined).
        """
        if self.value == 0.0:
            raise InvalidInputError("The relative error of a zero value is undefined.")
        return self.error / abs(self.value)

    @property
    def interval(self) -> tuple[float, float]:
        """``(value - error, value + error)`` (about 68 % if normal)."""
        return (self.value - self.error, self.value + self.error)

    def __str__(self) -> str:
        """Format as ``value ± error`` (error rounded to 2 significant digits).

        Very small or very large numbers use a common power of ten:
        ``(6.67430 ± 0.00015)e-11``.
        """
        if self.error == 0.0:
            return f"{self.value!r} ± 0"
        decimals = 1 - math.floor(math.log10(self.error))
        if decimals > 6 or decimals < -6:
            exponent = math.floor(math.log10(max(abs(self.value), self.error)))
            scale = 10.0**exponent
            inner = _fixed(self.value / scale, self.error / scale)
            return f"({inner})e{exponent}"
        return _fixed(self.value, self.error)

    # -- arithmetic (independent operands, first order) -------------------------

    def __neg__(self) -> "Measure":
        """Opposite: same error."""
        return Measure(-self.value, self.error)

    def __pos__(self) -> "Measure":
        """Return the measure unchanged."""
        return self

    def __add__(self, other: object) -> "Measure":
        """Sum: errors add in quadrature."""
        o = _coerce(other)
        if o is None:
            return NotImplemented
        return Measure(self.value + o.value, math.hypot(self.error, o.error))

    __radd__ = __add__

    def __sub__(self, other: object) -> "Measure":
        """Difference: errors add in quadrature."""
        o = _coerce(other)
        if o is None:
            return NotImplemented
        return Measure(self.value - o.value, math.hypot(self.error, o.error))

    def __rsub__(self, other: object) -> "Measure":
        """Reflected difference."""
        o = _coerce(other)
        if o is None:
            return NotImplemented
        return o - self

    def __mul__(self, other: object) -> "Measure":
        """Product: ``var = (b*da)^2 + (a*db)^2``."""
        o = _coerce(other)
        if o is None:
            return NotImplemented
        return Measure(
            self.value * o.value,
            math.hypot(o.value * self.error, self.value * o.error),
        )

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> "Measure":
        """Quotient: ``var = (da/b)^2 + (a*db/b^2)^2``.

        Raises:
            InvalidInputError: Division by a zero value.
        """
        o = _coerce(other)
        if o is None:
            return NotImplemented
        if o.value == 0.0:
            raise InvalidInputError("Division by a measure whose value is 0.")
        return Measure(
            self.value / o.value,
            math.hypot(self.error / o.value, self.value * o.error / o.value**2),
        )

    def __rtruediv__(self, other: object) -> "Measure":
        """Reflected quotient."""
        o = _coerce(other)
        if o is None:
            return NotImplemented
        return o / self

    def __pow__(self, exponent: object) -> "Measure":
        """Power with an **exact** exponent: ``error = |n * x^(n-1)| * dx``.

        Raises:
            InvalidInputError: If the exponent is not an exact real number, or the
                result is not real (negative base with a non-integer exponent),
                or ``0 ** negative``.
        """
        if isinstance(exponent, Measure | bool):
            raise InvalidInputError(
                "The exponent must be an exact number; use propagate() for an "
                "uncertain exponent."
            )
        if not isinstance(exponent, Real):
            return NotImplemented
        n = float(exponent)
        if self.value < 0.0 and n != math.floor(n):
            raise InvalidInputError(
                "A negative value cannot be raised to a non-integer power."
            )
        if self.value == 0.0 and n < 0.0:
            raise InvalidInputError("0 cannot be raised to a negative power.")
        value = self.value**n
        slope = n * self.value ** (n - 1.0) if n != 0.0 else 0.0
        return Measure(value, abs(slope) * self.error)

    def is_compatible_with(self, other: "Measure", coverage: float = 2.0) -> bool:
        """Whether two independent measures agree within ``coverage`` sigmas.

        ``abs(a - b) <= coverage * sqrt(ea^2 + eb^2)``. ``coverage = 2`` is about
        95 % for normal errors. Two exact measures are compatible only if equal.

        Raises:
            InvalidInputError: If ``coverage`` is not positive.
        """
        if not isinstance(other, Measure):
            raise InvalidInputError("other must be a Measure.")
        k = require_finite(coverage, "coverage")
        if k <= 0.0:
            raise InvalidInputError("coverage must be strictly positive.")
        return abs(self.value - other.value) <= k * math.hypot(self.error, other.error)


def _fixed(value: float, error: float) -> str:
    """``value ± error`` with the error rounded to 2 significant digits."""
    decimals = 1 - math.floor(math.log10(error))
    error = round(error, decimals)
    value = round(value, decimals)
    if decimals <= 0:
        return f"{int(value)} ± {int(error)}"
    return f"{value:.{decimals}f} ± {error:.{decimals}f}"


def _coerce(other: object) -> Measure | None:
    if isinstance(other, Measure):
        return other
    if isinstance(other, Real) and not isinstance(other, bool):
        return Measure(float(other), 0.0)
    return None
