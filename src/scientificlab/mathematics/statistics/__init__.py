"""Statistics: descriptive measures, regression, intervals, hypothesis tests.

All results are numeric (NumPy / SciPy). Each function documents the estimator
used (for example sample variance with ``ddof=1``) and raises an explicit error
when a statistic is undefined for the data.
"""

from scientificlab.mathematics.statistics.descriptive import (
    Summary,
    correlation,
    covariance,
    describe,
    mean,
    median,
    quantile,
    standard_deviation,
    variance,
)
from scientificlab.mathematics.statistics.hypothesis import (
    HypothesisTest,
    anova_oneway,
    chi_square_goodness_of_fit,
    chi_square_independence,
    t_test_one_sample,
    t_test_paired,
    t_test_welch,
)
from scientificlab.mathematics.statistics.inference import (
    ConfidenceInterval,
    confidence_interval_mean,
    normal_cdf,
    normal_pdf,
    normal_quantile,
)
from scientificlab.mathematics.statistics.regression import (
    LinearFit,
    linear_regression,
)

__all__ = [
    "ConfidenceInterval",
    "HypothesisTest",
    "LinearFit",
    "Summary",
    "anova_oneway",
    "chi_square_goodness_of_fit",
    "chi_square_independence",
    "confidence_interval_mean",
    "correlation",
    "covariance",
    "describe",
    "linear_regression",
    "mean",
    "median",
    "normal_cdf",
    "normal_pdf",
    "normal_quantile",
    "quantile",
    "standard_deviation",
    "t_test_one_sample",
    "t_test_paired",
    "t_test_welch",
    "variance",
]
