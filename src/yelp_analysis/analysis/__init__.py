"""Statistical analysis modules for descriptive, correlation, hypothesis, and regression work."""

from yelp_analysis.analysis.correlation import (
    compute_correlation_matrix,
    compute_correlations,
)
from yelp_analysis.analysis.descriptive import (
    compute_basic_probabilities,
    compute_binomial_analysis,
    compute_category_summary,
    compute_city_probabilities,
    compute_confidence_interval,
    compute_descriptive_statistics,
    compute_popularity_segments,
    compute_price_summary,
    compute_rating_frequency,
    compute_review_time_series,
    compute_state_summary,
    detect_review_count_outliers,
    wilson_confidence_interval,
)
from yelp_analysis.analysis.hypothesis_testing import (
    apply_fdr_correction,
    run_attribute_comparisons,
    run_category_comparisons,
    run_group_variance_test,
    run_high_vs_low_review_test,
    run_open_closed_ttest,
)
from yelp_analysis.analysis.regression import run_rating_regression

__all__ = [
    "apply_fdr_correction",
    "compute_basic_probabilities",
    "compute_binomial_analysis",
    "compute_category_summary",
    "compute_city_probabilities",
    "compute_confidence_interval",
    "compute_correlation_matrix",
    "compute_correlations",
    "compute_descriptive_statistics",
    "compute_popularity_segments",
    "compute_price_summary",
    "compute_rating_frequency",
    "compute_review_time_series",
    "compute_state_summary",
    "detect_review_count_outliers",
    "run_attribute_comparisons",
    "run_category_comparisons",
    "run_group_variance_test",
    "run_high_vs_low_review_test",
    "run_open_closed_ttest",
    "run_rating_regression",
    "wilson_confidence_interval",
]
