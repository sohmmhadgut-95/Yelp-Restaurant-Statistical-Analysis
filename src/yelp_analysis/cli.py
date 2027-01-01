"""Command-line interface for running the Yelp Restaurant Statistical Analysis pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from yelp_analysis.pipeline import run_analysis
from yelp_analysis.utils.config import (
    DEFAULT_ALPHA,
    DEFAULT_BINOM_K,
    DEFAULT_BINOM_N,
    DEFAULT_CONFIDENCE_LEVEL,
    DEFAULT_MIN_GROUP_SIZE,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TOP_CATEGORIES,
    AnalysisConfig,
    resolve_default_input_path,
)
from yelp_analysis.utils.logging_utils import setup_logging


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="yelp-analysis",
        description="Run reproducible statistical analysis on Yelp restaurant datasets.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to raw Yelp business dataset (CSV, TSV, JSON, JSONL, Excel, Parquet). "
             "Defaults to data/raw/restaurants.csv or ./restaurants.csv if present.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for tables, figures, and reports (default: outputs).",
    )
    parser.add_argument("--reviews", type=Path, default=None, help="Optional Yelp reviews dataset.")
    parser.add_argument("--tips", type=Path, default=None, help="Optional Yelp tips dataset.")
    parser.add_argument("--checkins", type=Path, default=None, help="Optional Yelp check-ins dataset.")
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=DEFAULT_MIN_GROUP_SIZE,
        help="Minimum restaurant count per city/state/category/attribute group (default: 30).",
    )
    parser.add_argument(
        "--binom-n",
        type=int,
        default=DEFAULT_BINOM_N,
        help="Number of trials n for the binomial model (default: 10).",
    )
    parser.add_argument(
        "--binom-k",
        type=int,
        default=DEFAULT_BINOM_K,
        help="Target successes k for P(X = k) and P(X >= k) (default: 7).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Significance level for hypothesis tests and FDR threshold (default: 0.05).",
    )
    parser.add_argument(
        "--confidence-level",
        type=float,
        default=DEFAULT_CONFIDENCE_LEVEL,
        help="Confidence level for interval estimation (default: 0.95).",
    )
    parser.add_argument(
        "--top-categories",
        type=int,
        default=DEFAULT_TOP_CATEGORIES,
        help="Number of top non-generic restaurant categories to analyze (default: 15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Deterministic random seed for sampling and ML models (default: 42).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Optional chunk size for streaming large CSV/JSONL files.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG charts.")
    parser.add_argument("--no-regression", action="store_true", help="Skip regression modeling.")
    parser.add_argument(
        "--no-processed-data",
        action="store_true",
        help="Do not write cleaned_yelp_restaurants.csv and review_count_outliers.csv.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> AnalysisConfig:
    """Parse CLI arguments into a validated AnalysisConfig."""
    args = build_parser().parse_args(argv)
    return AnalysisConfig(
        input_path=resolve_default_input_path(args.input),
        output_dir=args.output_dir,
        reviews_path=args.reviews,
        tips_path=args.tips,
        checkins_path=args.checkins,
        min_group_size=args.min_group_size,
        binom_n=args.binom_n,
        binom_k=args.binom_k,
        alpha=args.alpha,
        confidence_level=args.confidence_level,
        top_categories=args.top_categories,
        random_seed=args.seed,
        chunk_size=args.chunk_size,
        run_regression=not args.no_regression,
        save_plots=not args.no_plots,
        save_processed_data=not args.no_processed_data,
        log_level=args.log_level,
    )


def print_summary(results: dict[str, Any]) -> None:
    """Print a concise console report of key findings."""
    ci = results["confidence_interval"].iloc[0]
    binom_row = results["binomial_results"].iloc[0]
    hyp = results["hypothesis_test_results"].iloc[0]
    outliers = results["outlier_summary"]

    print(
        f"Loaded {results['raw_count']:,} businesses -> "
        f"{results['restaurant_count']:,} unique restaurants."
    )
    print(
        f"{int(ci['Confidence level'] * 100)}% CI for mean rating: {ci['Mean rating']:.4f} "
        f"[{ci['Lower bound']:.4f}, {ci['Upper bound']:.4f}]"
    )
    print(
        f"Binomial P(X = {int(binom_row['Required successes (k)'])} | "
        f"n = {int(binom_row['Number of trials (n)'])}, "
        f"p = {binom_row['Success probability (p)']:.4f}) = "
        f"{binom_row['P(X = k)']:.4f} (P(X >= k) = {binom_row['P(X >= k)']:.4f})"
    )
    print(
        f"Review-count outliers (IQR > {outliers['upper_bound']:.1f}): "
        f"{outliers['outlier_count']:,} ({outliers['outlier_percentage']:.2f}%)"
    )
    print(
        f"Open vs. Closed (Welch t): t = {hyp['T-statistic']:.4f}, "
        f"p = {hyp['P-value (formatted)']}, pooled d = {hyp['Cohens d (pooled)']:.4f} "
        f"({hyp['Effect magnitude']}) -> {hyp['Decision']}"
    )
    if results.get("regression_results") is not None:
        best = results["regression_results"]["metrics"].iloc[0]
        print(
            f"Best regression model: {best['Model']} "
            f"(Test R² = {best['Test_R2']:.4f}, RMSE = {best['Test_RMSE']:.4f}, MAE = {best['Test_MAE']:.4f})"
        )
    print(f"Tables:  {results['tables_dir']}")
    print(f"Reports: {results['reports_dir']}")
    if results["saved_figures"]:
        print(f"Figures: {len(results['saved_figures'])} saved to {results['figures_dir']}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    config = parse_args(argv)
    setup_logging(config.log_level)
    results = run_analysis(config)
    print_summary(results)
    return 0
