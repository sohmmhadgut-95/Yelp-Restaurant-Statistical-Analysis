#!/usr/bin/env python3
"""Backward-compatible CLI entrypoint and re-export shim.

The modular implementation lives under ``src/yelp_analysis/``. This file preserves
compatibility with ``python3 analyze_restaurants.py`` and existing notebook imports.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from yelp_analysis.analysis import (  # noqa: E402
    compute_basic_probabilities,
    compute_binomial_analysis,
    compute_category_summary,
    compute_city_probabilities,
    compute_confidence_interval,
    compute_correlation_matrix,
    compute_correlations,
    compute_descriptive_statistics,
    compute_popularity_segments,
    compute_price_summary,
    compute_rating_frequency,
    compute_state_summary,
    detect_review_count_outliers,
    run_attribute_comparisons,
    run_category_comparisons,
    run_group_variance_test,
    run_high_vs_low_review_test,
    run_open_closed_ttest,
    run_rating_regression,
)
from yelp_analysis.cli import main, parse_args, print_summary  # noqa: E402
from yelp_analysis.data import clean_restaurant_data, load_dataset, load_raw_data  # noqa: E402
from yelp_analysis.pipeline import run_analysis  # noqa: E402
from yelp_analysis.utils import (  # noqa: E402
    DEFAULT_ALPHA,
    DEFAULT_BINOM_K,
    DEFAULT_BINOM_N,
    DEFAULT_INPUT,
    DEFAULT_MIN_GROUP_SIZE,
    DEFAULT_OUTPUT_DIR,
    PALETTE,
    REQUIRED_COLUMNS,
    AnalysisConfig,
)
from yelp_analysis.visualization import configure_plot_style, generate_figures  # noqa: E402

__all__ = [
    "AnalysisConfig",
    "DEFAULT_ALPHA",
    "DEFAULT_BINOM_K",
    "DEFAULT_BINOM_N",
    "DEFAULT_INPUT",
    "DEFAULT_MIN_GROUP_SIZE",
    "DEFAULT_OUTPUT_DIR",
    "PALETTE",
    "REQUIRED_COLUMNS",
    "clean_restaurant_data",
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
    "compute_state_summary",
    "configure_plot_style",
    "detect_review_count_outliers",
    "generate_figures",
    "load_dataset",
    "load_raw_data",
    "main",
    "parse_args",
    "print_summary",
    "run_analysis",
    "run_attribute_comparisons",
    "run_category_comparisons",
    "run_group_variance_test",
    "run_high_vs_low_review_test",
    "run_open_closed_ttest",
    "run_rating_regression",
]

if __name__ == "__main__":
    raise SystemExit(main())
