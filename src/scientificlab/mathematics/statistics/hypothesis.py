"""Classical hypothesis tests: Student/Welch/paired t, chi-square, one-way ANOVA.

Every test returns a :class:`HypothesisTest` with the statistic, the p-value,
the degrees of freedom and the assumptions behind it. The p-value is computed
from the exact reference distribution (Student ``t``, ``chi2``, ``F``); it is
the probability, **under the null hypothesis**, of a statistic at least as
extreme as the one observed. It is *not* the probability that the null
hypothesis is true.

The functions never decide for you: :meth:`HypothesisTest.reject` compares the
p-value with a significance level you choose.
"""

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from scientificlab.utils.exceptions import (
    ApproximationWarning,
    InvalidInputError,
)
from scientificlab.utils.validation import (
    as_array,
    as_vector,
    require_finite,
)

_ALTERNATIVES = ("two-sided", "less", "greater")
_MIN_EXPECTED_COUNT = 5.0


@dataclass(frozen=True)
class HypothesisTest:
    """Outcome of a hypothesis test.

    Attributes:
        name: Name of the test.
        statistic: Value of the test statistic (``t``, ``chi2`` or ``F``).
        p_value: P-value under the null hypothesis, in ``[0, 1]``.
        df: Degrees of freedom: a float, or a ``(between, within)`` pair for ANOVA.
        alternative: ``"two-sided"``, ``"less"`` or ``"greater"`` (``"upper-tail"``
            for the chi-square and F tests, which are one-sided by construction).
        assumptions: Conditions under which the p-value is reliable.
        details: Test-specific extras (means, expected counts, ...).
    """

    name: str
    statistic: float
    p_value: float
    df: float | tuple[float, float]
    alternative: str
    assumptions: tuple[str, ...] = ()
    details: dict[str, object] = field(default_factory=dict)

    def reject(self, alpha: float = 0.05) -> bool:
        """``True`` if the null hypothesis is rejected at significance ``alpha``.

        Raises:
            InvalidInputError: If ``alpha`` is not strictly between 0 and 1.
        """
        if isinstance(alpha, bool) or not 0.0 < alpha < 1.0:
            raise InvalidInputError(
                f"alpha must be strictly between 0 and 1, got {alpha!r}."
            )
        return self.p_value < alpha


def _check_alternative(alternative: str) -> str:
    if alternative not in _ALTERNATIVES:
        raise InvalidInputError(
            f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}."
        )
    return alternative


def _t_p_value(t: float, df: float, alternative: str) -> float:
    if alternative == "less":
        return float(stats.t.cdf(t, df))
    if alternative == "greater":
        return float(stats.t.sf(t, df))
    return float(min(1.0, 2.0 * stats.t.sf(abs(t), df)))


def _require_variance(values: np.ndarray, name: str) -> None:
    if values.size < 2:
        raise InvalidInputError(f"{name} needs at least 2 values.")
    if float(np.ptp(values)) == 0.0:
        raise InvalidInputError(
            f"{name} is constant: its variance is 0, so the test statistic is "
            "undefined."
        )


_T_ASSUMPTIONS = (
    "independent observations",
    "approximately normal data, or a large sample",
)


def t_test_one_sample(
    data: ArrayLike, popmean: float, alternative: str = "two-sided"
) -> HypothesisTest:
    """One-sample Student t-test of ``H0: mean = popmean``.

    ``t = (mean - popmean) / (s / sqrt(n))`` with ``n - 1`` degrees of freedom,
    where ``s`` is the sample standard deviation (``ddof=1``).

    Args:
        data: At least two values, not all equal.
        popmean: Hypothesised mean.
        alternative: ``"two-sided"``, ``"less"`` or ``"greater"``.

    Raises:
        InvalidInputError: Invalid data or ``alternative``; constant data.
    """
    _check_alternative(alternative)
    values = as_vector(data, "data")
    mu = require_finite(popmean, "popmean")
    _require_variance(values, "data")
    n = values.size
    sem = float(np.std(values, ddof=1)) / math.sqrt(n)
    t = (float(np.mean(values)) - mu) / sem
    df = float(n - 1)
    return HypothesisTest(
        "one-sample t-test",
        t,
        _t_p_value(t, df, alternative),
        df,
        alternative,
        _T_ASSUMPTIONS,
        {"mean": float(np.mean(values)), "popmean": mu, "n": int(n)},
    )


def t_test_welch(
    a: ArrayLike, b: ArrayLike, alternative: str = "two-sided"
) -> HypothesisTest:
    """Welch's two-sample t-test of ``H0: mean(a) = mean(b)``.

    Does **not** assume equal variances. ``t = (mean_a - mean_b) / sqrt(s_a^2/n_a
    + s_b^2/n_b)``; the degrees of freedom follow the Welch-Satterthwaite
    formula and are generally not an integer. ``"greater"`` tests
    ``mean(a) > mean(b)``.

    Raises:
        InvalidInputError: Invalid data or ``alternative``; a constant sample.
    """
    _check_alternative(alternative)
    x = as_vector(a, "a")
    y = as_vector(b, "b")
    _require_variance(x, "a")
    _require_variance(y, "b")
    vx = float(np.var(x, ddof=1)) / x.size
    vy = float(np.var(y, ddof=1)) / y.size
    t = (float(np.mean(x)) - float(np.mean(y))) / math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx**2 / (x.size - 1) + vy**2 / (y.size - 1))
    return HypothesisTest(
        "Welch two-sample t-test",
        t,
        _t_p_value(t, df, alternative),
        df,
        alternative,
        (*_T_ASSUMPTIONS, "the two samples are independent of each other"),
        {
            "mean_a": float(np.mean(x)),
            "mean_b": float(np.mean(y)),
            "n_a": int(x.size),
            "n_b": int(y.size),
        },
    )


def t_test_paired(
    a: ArrayLike, b: ArrayLike, alternative: str = "two-sided"
) -> HypothesisTest:
    """Paired t-test of ``H0: mean(a - b) = 0`` (same units measured twice).

    Equivalent to a one-sample t-test on the differences ``a - b``.

    Raises:
        InvalidInputError: Unequal lengths, invalid data, or all differences equal.
    """
    x = as_vector(a, "a")
    y = as_vector(b, "b")
    if x.size != y.size:
        raise InvalidInputError(
            f"a and b must have the same length, got {x.size} and {y.size}."
        )
    result = t_test_one_sample(x - y, 0.0, alternative)
    return HypothesisTest(
        "paired t-test",
        result.statistic,
        result.p_value,
        result.df,
        result.alternative,
        (
            "independent pairs",
            "approximately normal differences, or a large sample",
        ),
        {"mean_difference": result.details["mean"], "n": result.details["n"]},
    )


def _warn_small_expected(expected: np.ndarray) -> None:
    if float(np.min(expected)) < _MIN_EXPECTED_COUNT:
        warnings.warn(
            "Some expected counts are below 5: the chi-square approximation may be "
            "unreliable.",
            ApproximationWarning,
            stacklevel=3,
        )


def chi_square_goodness_of_fit(
    observed: ArrayLike, expected: ArrayLike | None = None
) -> HypothesisTest:
    """Chi-square goodness-of-fit test.

    ``chi2 = sum((O - E)^2 / E)`` with ``k - 1`` degrees of freedom.

    Args:
        observed: Counts per category (non-negative, at least two categories).
        expected: Expected **counts** (same total as ``observed``). If omitted,
            all categories are equally likely.

    Raises:
        InvalidInputError: Negative counts, a single category, non-positive
            expected counts, or totals that differ by more than rounding.

    Warns:
        ApproximationWarning: If an expected count is below 5.
    """
    obs = as_vector(observed, "observed")
    if obs.size < 2:
        raise InvalidInputError("observed needs at least 2 categories.")
    if np.any(obs < 0):
        raise InvalidInputError("observed counts must be non-negative.")
    if expected is None:
        exp = np.full(obs.size, float(np.sum(obs)) / obs.size)
    else:
        exp = as_vector(expected, "expected")
        if exp.size != obs.size:
            raise InvalidInputError(
                "observed and expected must have the same length, got "
                f"{obs.size} and {exp.size}."
            )
    if np.any(exp <= 0):
        raise InvalidInputError("expected counts must be strictly positive.")
    if not math.isclose(float(np.sum(obs)), float(np.sum(exp)), rel_tol=1e-9):
        raise InvalidInputError(
            "observed and expected must have the same total "
            f"({float(np.sum(obs))} vs {float(np.sum(exp))}); give expected counts, "
            "not proportions."
        )
    _warn_small_expected(exp)
    chi2 = float(np.sum((obs - exp) ** 2 / exp))
    df = float(obs.size - 1)
    return HypothesisTest(
        "chi-square goodness of fit",
        chi2,
        float(stats.chi2.sf(chi2, df)),
        df,
        "upper-tail",
        ("independent observations", "expected counts of at least 5"),
        {"expected": exp},
    )


def chi_square_independence(table: ArrayLike) -> HypothesisTest:
    """Chi-square test of independence on a contingency table of counts.

    Expected counts are ``row_total * column_total / grand_total`` and the
    degrees of freedom ``(rows - 1) * (columns - 1)``. **No continuity
    (Yates) correction** is applied, so 2x2 tables match
    ``scipy.stats.chi2_contingency(table, correction=False)``.

    Raises:
        InvalidInputError: Not a 2-D table of at least 2x2 non-negative counts,
            or an empty row/column (zero expected count).

    Warns:
        ApproximationWarning: If an expected count is below 5.
    """
    counts = as_array(table, "table", ndim=2)
    if counts.shape[0] < 2 or counts.shape[1] < 2:
        raise InvalidInputError("table must be at least 2x2.")
    if np.any(counts < 0):
        raise InvalidInputError("table counts must be non-negative.")
    rows = counts.sum(axis=1)
    cols = counts.sum(axis=0)
    if np.any(rows == 0) or np.any(cols == 0):
        raise InvalidInputError(
            "table has an empty row or column: expected counts would be 0."
        )
    expected = np.outer(rows, cols) / float(counts.sum())
    _warn_small_expected(expected)
    chi2 = float(np.sum((counts - expected) ** 2 / expected))
    df = float((counts.shape[0] - 1) * (counts.shape[1] - 1))
    return HypothesisTest(
        "chi-square test of independence",
        chi2,
        float(stats.chi2.sf(chi2, df)),
        df,
        "upper-tail",
        ("independent observations", "expected counts of at least 5"),
        {"expected": expected},
    )


def anova_oneway(groups: Sequence[ArrayLike]) -> HypothesisTest:
    """One-way analysis of variance: ``H0`` all group means are equal.

    ``F = (SS_between / (k - 1)) / (SS_within / (N - k))``. A significant result
    says *some* means differ, not which ones.

    Args:
        groups: At least two groups, each with at least one value; at least one
            group must have two or more values (``N > k``).

    Raises:
        InvalidInputError: Fewer than two groups, invalid data, ``N <= k``, or no
            variation at all within the groups.
    """
    if isinstance(groups, np.ndarray) or len(groups) < 2:
        raise InvalidInputError("anova_oneway needs a sequence of at least 2 groups.")
    arrays = [as_vector(g, f"groups[{i}]") for i, g in enumerate(groups)]
    k = len(arrays)
    n_total = sum(a.size for a in arrays)
    if n_total <= k:
        raise InvalidInputError(
            "anova_oneway needs more observations than groups (some group must "
            "have at least 2 values)."
        )
    grand = float(np.mean(np.concatenate(arrays)))
    ss_between = sum(a.size * (float(np.mean(a)) - grand) ** 2 for a in arrays)
    ss_within = sum(float(np.sum((a - np.mean(a)) ** 2)) for a in arrays)
    if ss_within == 0.0:
        raise InvalidInputError(
            "There is no variation within the groups: the F statistic is undefined."
        )
    df_between = float(k - 1)
    df_within = float(n_total - k)
    f = (ss_between / df_between) / (ss_within / df_within)
    return HypothesisTest(
        "one-way ANOVA",
        f,
        float(stats.f.sf(f, df_between, df_within)),
        (df_between, df_within),
        "upper-tail",
        (
            "independent observations",
            "approximately normal groups",
            "similar variances across groups",
        ),
        {
            "group_means": tuple(float(np.mean(a)) for a in arrays),
            "ss_between": ss_between,
            "ss_within": ss_within,
        },
    )
