"""Uncertainty propagation: closed forms, numerical derivatives, Monte Carlo."""

import math

import numpy as np
import pytest

from scientificlab.uncertainty import (
    Measure,
    cos,
    exp,
    from_constant,
    log,
    monte_carlo,
    partial_derivatives,
    propagate,
    sin,
    sqrt,
    weighted_mean,
)
from scientificlab.utils.exceptions import (
    ApproximationWarning,
    InvalidInputError,
)

X = Measure(10.0, 0.3)
Y = Measure(5.0, 0.4)


class TestMeasure:
    def test_validation(self):
        with pytest.raises(InvalidInputError):
            Measure(1.0, -0.1)
        with pytest.raises(InvalidInputError):
            Measure(float("nan"), 0.1)
        with pytest.raises(InvalidInputError):
            Measure(1.0, float("inf"))
        with pytest.raises(InvalidInputError):
            Measure(True, 0.1)  # type: ignore[arg-type]

    def test_immutable(self):
        with pytest.raises(AttributeError):
            X.value = 3.0  # type: ignore[misc]

    def test_relative_error_and_interval(self):
        assert X.relative_error == pytest.approx(0.03)
        assert X.interval == pytest.approx((9.7, 10.3))
        with pytest.raises(InvalidInputError):
            Measure(0.0, 0.1).relative_error  # noqa: B018

    @pytest.mark.parametrize(
        ("measure", "text"),
        [
            (Measure(12.3456, 0.0432), "12.346 ± 0.043"),
            (Measure(1234.0, 56.7), "1234 ± 57"),
            (Measure(1500.0, 123.0), "1500 ± 120"),
            (Measure(9.81, 0.0), "9.81 ± 0"),
            (Measure(0.5, 0.25), "0.50 ± 0.25"),
            (Measure(6.6743e-11, 1.5e-15), "(6.67430 ± 0.00015)e-11"),
            (Measure(-3e-9, 2e-12), "(-3.0000 ± 0.0020)e-9"),
        ],
    )
    def test_str_rounds_error_to_two_digits(self, measure, text):
        assert str(measure) == text


class TestArithmetic:
    def test_sum_adds_in_quadrature(self):
        result = X + Y
        assert result.value == 15.0
        assert result.error == pytest.approx(0.5)  # hypot(0.3, 0.4)

    def test_difference(self):
        result = X - Y
        assert result.value == 5.0
        assert result.error == pytest.approx(0.5)

    def test_product(self):
        result = X * Y
        assert result.value == 50.0
        assert result.error == pytest.approx(math.hypot(5 * 0.3, 10 * 0.4))

    def test_quotient(self):
        result = X / Y
        assert result.value == 2.0
        assert result.error == pytest.approx(math.hypot(0.3 / 5, 10 * 0.4 / 25))

    def test_with_exact_numbers_both_sides(self):
        assert (X + 1).value == 11.0 and (X + 1).error == X.error
        assert (1 + X).value == 11.0
        assert (3 * X).error == pytest.approx(0.9)
        assert (X * 3).error == pytest.approx(0.9)
        assert (20 - X).value == 10.0 and (20 - X).error == X.error
        assert (X / 2).error == pytest.approx(0.15)
        reciprocal = 1 / Y
        assert reciprocal.value == pytest.approx(0.2)
        assert reciprocal.error == pytest.approx(0.4 / 25)

    def test_negation(self):
        assert (-X).value == -10.0 and (-X).error == X.error

    def test_power_exact_exponent(self):
        result = X**2
        assert result.value == 100.0
        assert result.error == pytest.approx(2 * 10 * 0.3)
        assert (X**0.5).error == pytest.approx(0.5 * 10**-0.5 * 0.3)
        assert (X**0).error == 0.0
        cube = Measure(-2.0, 0.1) ** 3
        assert cube.value == -8.0
        assert cube.error == pytest.approx(1.2)

    def test_power_errors(self):
        with pytest.raises(InvalidInputError, match="exact"):
            X**Y
        with pytest.raises(InvalidInputError, match="non-integer"):
            Measure(-4.0, 0.1) ** 0.5
        with pytest.raises(InvalidInputError, match="negative power"):
            Measure(0.0, 0.1) ** -1

    def test_division_by_zero_value(self):
        with pytest.raises(InvalidInputError):
            X / Measure(0.0, 0.1)
        with pytest.raises(InvalidInputError):
            X / 0

    def test_unsupported_operand(self):
        with pytest.raises(TypeError):
            X + "a"  # type: ignore[operator]

    def test_correlation_is_not_tracked(self):
        # Documented limitation: x - x treats the operands as independent.
        diff = X - X
        assert diff.value == 0.0
        assert diff.error == pytest.approx(math.sqrt(2) * 0.3)

    def test_matches_propagate(self):
        for op in (
            lambda a, b: a + b,
            lambda a, b: a - b,
            lambda a, b: a * b,
            lambda a, b: a / b,
        ):
            closed = op(X, Y)
            numeric = propagate(op, X, Y)
            assert numeric.value == pytest.approx(closed.value)
            assert numeric.error == pytest.approx(closed.error, rel=1e-6)


class TestCompatibility:
    def test_compatible(self):
        assert Measure(9.8, 0.1).is_compatible_with(Measure(9.81, 0.01))
        assert not Measure(9.0, 0.1).is_compatible_with(Measure(9.81, 0.01))

    def test_coverage(self):
        a, b = Measure(0.0, 1.0), Measure(2.5, 0.0)
        assert not a.is_compatible_with(b, coverage=2.0)
        assert a.is_compatible_with(b, coverage=3.0)

    def test_exact_measures_must_be_equal(self):
        assert Measure(1.0).is_compatible_with(Measure(1.0))
        assert not Measure(1.0).is_compatible_with(Measure(1.0 + 1e-9))

    def test_invalid(self):
        with pytest.raises(InvalidInputError):
            X.is_compatible_with(Y, coverage=0)
        with pytest.raises(InvalidInputError):
            X.is_compatible_with(3.0)  # type: ignore[arg-type]


class TestPropagate:
    def test_pendulum_gravity(self):
        # g = 4 pi^2 L / T^2: (dg/g)^2 = (dL/L)^2 + (2 dT/T)^2
        length, period = Measure(1.000, 0.002), Measure(2.007, 0.005)

        def g(l_, t_):
            return 4 * math.pi**2 * l_ / t_**2

        result = propagate(g, length, period)
        expected_value = 4 * math.pi**2 * 1.0 / 2.007**2
        expected_rel = math.hypot(0.002 / 1.0, 2 * 0.005 / 2.007)
        assert result.value == pytest.approx(expected_value)
        assert result.error == pytest.approx(expected_value * expected_rel, rel=1e-6)

    def test_single_argument_matches_analytic_derivative(self):
        result = propagate(math.sin, Measure(0.7, 0.01))
        assert result.error == pytest.approx(abs(math.cos(0.7)) * 0.01, rel=1e-7)

    def test_repeated_variable_handled_once(self):
        # f = x - x is identically 0: propagate sees the dependence, operators do not
        result = propagate(lambda a: a - a, X)
        assert result.value == 0.0
        assert result.error == pytest.approx(0.0, abs=1e-12)

    def test_partial_derivatives(self):
        slopes = partial_derivatives(lambda a, b: a * a * b, Measure(3.0, 0.1), Y)
        assert slopes[0] == pytest.approx(2 * 3.0 * 5.0, rel=1e-7)
        assert slopes[1] == pytest.approx(9.0, rel=1e-7)

    def test_value_zero_with_zero_error_uses_unit_scale(self):
        slopes = partial_derivatives(lambda a: 3 * a, Measure(0.0, 0.0))
        assert slopes[0] == pytest.approx(3.0)

    def test_large_relative_error_warns(self):
        with pytest.warns(ApproximationWarning):
            propagate(lambda a: a * 2, Measure(1.0, 0.5))

    def test_undefined_near_point(self):
        with pytest.raises(InvalidInputError, match="not defined"):
            propagate(math.sqrt, Measure(0.0, 0.1))
        with pytest.raises(InvalidInputError, match="not defined"):
            propagate(lambda a: 1 / a, Measure(0.0, 0.0))
        with pytest.raises(InvalidInputError, match="non-finite"):
            propagate(lambda a: float("inf"), X)

    def test_bad_arguments(self):
        with pytest.raises(InvalidInputError):
            propagate(math.sin)
        with pytest.raises(InvalidInputError):
            propagate(math.sin, 3.0)  # type: ignore[arg-type]
        with pytest.raises(InvalidInputError, match="real number"):
            propagate(lambda a: "x", X)  # type: ignore[arg-type,return-value]


class TestMonteCarlo:
    def test_agrees_with_first_order_for_small_errors(self):
        def g(l_, t_):
            return 4 * np.pi**2 * l_ / t_**2

        length, period = Measure(1.000, 0.002), Measure(2.007, 0.005)
        mc = monte_carlo(g, length, period, samples=400_000, seed=1)
        first = propagate(g, length, period)
        assert mc.value == pytest.approx(first.value, rel=1e-3)
        assert mc.error == pytest.approx(first.error, rel=0.01)

    def test_captures_non_linearity(self):
        # x**2 with x = 1 +/- 0.5: exact mean = 1 + 0.25, variance = 4*0.25 + 2*0.0625
        mc = monte_carlo(lambda a: a**2, Measure(1.0, 0.5), samples=400_000, seed=3)
        assert mc.value == pytest.approx(1.25, rel=0.01)
        assert mc.error == pytest.approx(math.sqrt(1.125), rel=0.01)
        # the first-order value 1 is off by 25 %, which monte_carlo exposes
        with pytest.warns(ApproximationWarning):
            first = propagate(lambda a: a**2, Measure(1.0, 0.5))
        assert first.value == 1.0

    def test_reproducible_with_seed(self):
        a = monte_carlo(np.sin, Measure(1.0, 0.1), seed=5)
        b = monte_carlo(np.sin, Measure(1.0, 0.1), seed=5)
        assert a == b

    def test_validation(self):
        with pytest.raises(InvalidInputError, match="samples"):
            monte_carlo(np.sin, X, samples=10)
        with pytest.raises(InvalidInputError, match="vectorise"):
            monte_carlo(lambda a: float(np.mean(a)), X)
        with (
            pytest.raises(InvalidInputError, match="non-finite"),
            np.errstate(invalid="ignore"),
        ):
            monte_carlo(np.log, Measure(0.1, 1.0), samples=2000, seed=2)


class TestWeightedMean:
    def test_equal_errors(self):
        result = weighted_mean([Measure(10, 1), Measure(12, 1)])
        assert result.value == pytest.approx(11.0)
        assert result.error == pytest.approx(1 / math.sqrt(2))

    def test_unequal_errors(self):
        result = weighted_mean([Measure(10, 1), Measure(12, 2)])
        assert result.value == pytest.approx(10.4)
        assert result.error == pytest.approx(1 / math.sqrt(1.25))

    def test_single_measure(self):
        assert weighted_mean([X]) == X

    def test_invalid(self):
        with pytest.raises(InvalidInputError):
            weighted_mean([])
        with pytest.raises(InvalidInputError, match="> 0"):
            weighted_mean([Measure(1.0, 0.0), Measure(2.0, 1.0)])


class TestFunctionsAndConstants:
    def test_sqrt(self):
        result = sqrt(Measure(25.0, 0.5))
        assert result.value == 5.0
        assert result.error == pytest.approx(0.05)
        assert sqrt(Measure(0.0)) == Measure(0.0, 0.0)
        with pytest.raises(InvalidInputError):
            sqrt(Measure(-1.0, 0.1))
        with pytest.raises(InvalidInputError):
            sqrt(Measure(0.0, 0.1))

    def test_exp_log_inverse(self):
        result = log(exp(X))
        assert result.value == pytest.approx(10.0)
        assert result.error == pytest.approx(0.3)
        with pytest.raises(InvalidInputError):
            log(Measure(0.0, 0.1))
        with pytest.raises(InvalidInputError, match="overflows"):
            exp(Measure(1e4, 1.0))

    def test_trigonometry(self):
        angle = Measure(math.pi / 6, 0.01)
        assert sin(angle).value == pytest.approx(0.5)
        assert sin(angle).error == pytest.approx(math.cos(math.pi / 6) * 0.01)
        assert cos(angle).error == pytest.approx(0.5 * 0.01)
        # sin^2 + cos^2 is exactly 1 (but operators ignore the correlation)
        assert sin(angle).value ** 2 + cos(angle).value ** 2 == pytest.approx(1.0)

    def test_from_constant(self):
        g = from_constant("G")
        assert g.value == 6.6743e-11 and g.error == 1.5e-15
        assert from_constant("speed of light") == Measure(299_792_458.0, 0.0)
        with pytest.raises(InvalidInputError):
            from_constant("not a constant")

    def test_constants_in_a_formula(self):
        # Gravitational force between two exact masses: relative error of G only
        force = (
            from_constant("G") * Measure(5.0e24) * Measure(7.0e22) / Measure(4e8) ** 2
        )
        assert force.relative_error == pytest.approx(1.5e-15 / 6.6743e-11)
