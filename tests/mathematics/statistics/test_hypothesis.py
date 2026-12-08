"""Hypothesis tests: hand-computed values and comparison with scipy.stats."""

import math
import warnings

import numpy as np
import pytest
from scipy import stats

from scientificlab.mathematics.statistics import (
    HypothesisTest,
    anova_oneway,
    chi_square_goodness_of_fit,
    chi_square_independence,
    t_test_one_sample,
    t_test_paired,
    t_test_welch,
)
from scientificlab.utils.exceptions import ApproximationWarning, InvalidInputError

RNG = np.random.default_rng(7)
A = RNG.normal(10.0, 2.0, 18)
B = RNG.normal(11.0, 3.5, 25)
ALTERNATIVES = ["two-sided", "less", "greater"]


class TestOneSample:
    def test_hand_value(self):
        # mean 4, s = 2, sem = 2/sqrt(3): t = 4*sqrt(3)/2 against mu = 0, df = 2
        result = t_test_one_sample([2, 4, 6], 0.0)
        assert result.statistic == pytest.approx(2 * math.sqrt(3), rel=1e-12)
        assert result.df == 2.0

    def test_mean_equals_popmean_gives_p_one(self):
        result = t_test_one_sample([1, 2, 3, 4, 5], 3.0)
        assert result.statistic == 0.0
        assert result.p_value == pytest.approx(1.0)

    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_matches_scipy(self, alternative):
        ours = t_test_one_sample(A, 9.5, alternative)
        ref = stats.ttest_1samp(A, 9.5, alternative=alternative)
        assert ours.statistic == pytest.approx(ref.statistic, rel=1e-12)
        assert ours.p_value == pytest.approx(ref.pvalue, rel=1e-10)

    def test_reject(self):
        result = t_test_one_sample([10.1, 9.9, 10.2, 10.0, 9.8, 10.1], 0.0)
        assert result.reject(0.05)
        assert not t_test_one_sample([1, 2, 3, 4, 5], 3.0).reject(0.05)

    def test_bad_alpha(self):
        with pytest.raises(InvalidInputError):
            t_test_one_sample(A, 0.0).reject(1.5)

    def test_constant_data_rejected(self):
        with pytest.raises(InvalidInputError, match="constant"):
            t_test_one_sample([3, 3, 3], 2.0)

    def test_too_few_values(self):
        with pytest.raises(InvalidInputError, match="at least 2"):
            t_test_one_sample([3.0], 2.0)

    def test_bad_alternative(self):
        with pytest.raises(InvalidInputError, match="alternative"):
            t_test_one_sample(A, 0.0, "bigger")

    def test_nan_and_popmean_rejected(self):
        with pytest.raises(InvalidInputError):
            t_test_one_sample([1.0, float("nan"), 2.0], 0.0)
        with pytest.raises(InvalidInputError):
            t_test_one_sample(A, float("inf"))


class TestWelch:
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_matches_scipy(self, alternative):
        ours = t_test_welch(A, B, alternative)
        ref = stats.ttest_ind(A, B, equal_var=False, alternative=alternative)
        assert ours.statistic == pytest.approx(ref.statistic, rel=1e-12)
        assert ours.p_value == pytest.approx(ref.pvalue, rel=1e-9)
        assert ours.df == pytest.approx(ref.df, rel=1e-12)

    def test_equal_variances_equal_sizes_gives_pooled_df(self):
        x = [1.0, 2.0, 3.0, 4.0]
        y = [2.0, 3.0, 4.0, 5.0]  # same variance, same size: df = n_a + n_b - 2
        result = t_test_welch(x, y)
        assert result.df == pytest.approx(6.0)
        assert result.statistic == pytest.approx(-1.0 / math.sqrt(2 * (5 / 3) / 4))

    def test_antisymmetric(self):
        ab = t_test_welch(A, B)
        ba = t_test_welch(B, A)
        assert ab.statistic == pytest.approx(-ba.statistic)
        assert ab.p_value == pytest.approx(ba.p_value)

    def test_constant_sample_rejected(self):
        with pytest.raises(InvalidInputError, match="constant"):
            t_test_welch([1, 1, 1], [1, 2, 3])


class TestPaired:
    def test_matches_scipy(self):
        x = A[:15]
        y = x + RNG.normal(0.4, 1.0, 15)
        ours = t_test_paired(x, y)
        ref = stats.ttest_rel(x, y)
        assert ours.statistic == pytest.approx(ref.statistic, rel=1e-12)
        assert ours.p_value == pytest.approx(ref.pvalue, rel=1e-10)
        assert ours.details["mean_difference"] == pytest.approx(np.mean(x - y))

    def test_unequal_lengths(self):
        with pytest.raises(InvalidInputError, match="same length"):
            t_test_paired([1, 2, 3], [1, 2])

    def test_identical_samples_have_constant_differences(self):
        with pytest.raises(InvalidInputError, match="constant"):
            t_test_paired([1, 2, 3], [1, 2, 3])


class TestChiSquareGoodnessOfFit:
    def test_fair_die_hand_value(self):
        # (25 + 4 + 1 + 4 + 0 + 100) / 10 = 13.4 with 5 degrees of freedom
        result = chi_square_goodness_of_fit([5, 8, 9, 8, 10, 20])
        assert result.statistic == pytest.approx(13.4)
        assert result.df == 5.0
        assert result.p_value == pytest.approx(0.01995, abs=1e-4)
        assert result.reject(0.05)

    def test_matches_scipy_with_expected(self):
        obs = [44, 56, 48, 52]
        exp = [50, 50, 50, 50]
        ours = chi_square_goodness_of_fit(obs, exp)
        ref = stats.chisquare(obs, exp)
        assert ours.statistic == pytest.approx(ref.statistic)
        assert ours.p_value == pytest.approx(ref.pvalue, rel=1e-10)

    def test_perfect_fit(self):
        result = chi_square_goodness_of_fit([10, 10, 10], [10, 10, 10])
        assert result.statistic == 0.0
        assert result.p_value == pytest.approx(1.0)

    def test_proportions_instead_of_counts_rejected(self):
        with pytest.raises(InvalidInputError, match="same total"):
            chi_square_goodness_of_fit([30, 70], [0.3, 0.7])

    def test_invalid_inputs(self):
        with pytest.raises(InvalidInputError, match="at least 2"):
            chi_square_goodness_of_fit([10])
        with pytest.raises(InvalidInputError, match="non-negative"):
            chi_square_goodness_of_fit([10, -1])
        with pytest.raises(InvalidInputError, match="same length"):
            chi_square_goodness_of_fit([10, 10], [10, 5, 5])
        with pytest.raises(InvalidInputError, match="strictly positive"):
            chi_square_goodness_of_fit([10, 10], [20, 0])

    def test_small_expected_counts_warn(self):
        with pytest.warns(ApproximationWarning):
            chi_square_goodness_of_fit([2, 3, 1])

    def test_no_warning_for_large_counts(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            chi_square_goodness_of_fit([20, 30, 25])


class TestChiSquareIndependence:
    def test_matches_scipy_without_correction(self):
        table = [[30, 20, 25], [15, 35, 40]]
        ours = chi_square_independence(table)
        chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
        assert ours.statistic == pytest.approx(chi2)
        assert ours.p_value == pytest.approx(p, rel=1e-10)
        assert ours.df == dof == 2
        np.testing.assert_allclose(ours.details["expected"], expected)

    def test_2x2_matches_scipy_no_yates(self):
        table = [[20, 30], [40, 10]]
        ours = chi_square_independence(table)
        ref = stats.chi2_contingency(table, correction=False)
        assert ours.statistic == pytest.approx(ref.statistic)
        assert ours.df == 1.0

    def test_independent_table_gives_zero(self):
        result = chi_square_independence([[10, 20], [20, 40]])
        assert result.statistic == pytest.approx(0.0, abs=1e-12)
        assert result.p_value == pytest.approx(1.0)

    def test_invalid_tables(self):
        with pytest.raises(InvalidInputError, match="2x2"):
            chi_square_independence([[1, 2]])
        with pytest.raises(InvalidInputError, match="non-negative"):
            chi_square_independence([[1, -2], [3, 4]])
        with pytest.raises(InvalidInputError, match="empty row or column"):
            chi_square_independence([[10, 0], [20, 0]])
        with pytest.raises(InvalidInputError, match="dimension"):
            chi_square_independence([1, 2, 3])

    def test_small_expected_counts_warn(self):
        with pytest.warns(ApproximationWarning):
            chi_square_independence([[1, 2], [3, 1]])


class TestAnova:
    def test_hand_value(self):
        # means 2, 3, 4; grand mean 3; SSB = 6, SSW = 6 -> F = (6/2) / (6/6) = 3
        result = anova_oneway([[1, 2, 3], [2, 3, 4], [3, 4, 5]])
        assert result.statistic == pytest.approx(3.0)
        assert result.df == (2.0, 6.0)
        assert result.details["ss_between"] == pytest.approx(6.0)
        assert result.details["ss_within"] == pytest.approx(6.0)

    def test_matches_scipy_unequal_groups(self):
        groups = [A, B, RNG.normal(12, 2, 11)]
        ours = anova_oneway(groups)
        ref = stats.f_oneway(*groups)
        assert ours.statistic == pytest.approx(ref.statistic, rel=1e-10)
        assert ours.p_value == pytest.approx(ref.pvalue, rel=1e-8)

    def test_two_groups_equals_squared_pooled_t(self):
        x, y = A[:10], B[:10]
        pooled = stats.ttest_ind(x, y, equal_var=True)
        assert anova_oneway([x, y]).statistic == pytest.approx(
            pooled.statistic**2, rel=1e-10
        )

    def test_identical_group_means_give_f_zero(self):
        result = anova_oneway([[1, 2, 3], [3, 2, 1]])
        assert result.statistic == pytest.approx(0.0, abs=1e-12)
        assert result.p_value == pytest.approx(1.0)

    def test_invalid_inputs(self):
        with pytest.raises(InvalidInputError, match="at least 2 groups"):
            anova_oneway([[1, 2, 3]])
        with pytest.raises(InvalidInputError, match="more observations"):
            anova_oneway([[1], [2], [3]])
        with pytest.raises(InvalidInputError, match="no variation"):
            anova_oneway([[1, 1], [2, 2]])
        with pytest.raises(InvalidInputError):
            anova_oneway([[1, 2], [float("nan"), 3]])


def test_result_is_immutable_and_typed():
    result = t_test_one_sample(A, 10.0)
    assert isinstance(result, HypothesisTest)
    with pytest.raises(AttributeError):
        result.p_value = 0.0  # type: ignore[misc]
    assert 0.0 <= result.p_value <= 1.0
