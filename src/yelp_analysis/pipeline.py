"""End-to-end orchestration for the Yelp Restaurant Statistical Analysis pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
)
from yelp_analysis.analysis.hypothesis_testing import (
    run_attribute_comparisons,
    run_category_comparisons,
    run_group_variance_test,
    run_high_vs_low_review_test,
    run_open_closed_ttest,
)
from yelp_analysis.analysis.regression import run_rating_regression
from yelp_analysis.data.cleaning import clean_restaurant_data
from yelp_analysis.data.ingestion import load_dataset, load_raw_data
from yelp_analysis.data.integration import integrate_business_tables
from yelp_analysis.data.validation import (
    build_data_quality_report,
    format_data_quality_markdown,
)
from yelp_analysis.utils.config import AnalysisConfig
from yelp_analysis.utils.logging_utils import get_logger
from yelp_analysis.visualization.plots import generate_figures

logger = get_logger("pipeline")


def _write_executive_summary_markdown(results: dict[str, Any], out_path: Path) -> None:
    """Save a structured, truthful Markdown summary of the computed analysis results."""
    ci = results["confidence_interval"].iloc[0]
    binom_row = results["binomial_results"].iloc[0]
    hyp = results["hypothesis_test_results"].iloc[0]
    outliers = results["outlier_summary"]
    desc = dict(
        zip(
            results["descriptive_statistics"]["Statistic"],
            results["descriptive_statistics"]["Value"],
            strict=True,
        )
    )

    lines = [
        "# Analysis Summary Report",
        "",
        f"- **Raw businesses loaded:** {results['raw_count']:,}",
        f"- **Unique restaurants analyzed:** {results['restaurant_count']:,}",
        f"- **Star rating mean / median / SD:** {desc['Mean']:.4f} / {desc['Median']:.2f} / {desc['Sample standard deviation']:.4f}",
        f"- **{int(ci['Confidence level'] * 100)}% CI for mean rating:** [{ci['Lower bound']:.4f}, {ci['Upper bound']:.4f}] (SE = {ci['Standard error']:.4f})",
        f"- **Binomial P(X = {int(binom_row['Required successes (k)'])} | n={int(binom_row['Number of trials (n)'])}, p={binom_row['Success probability (p)']:.4f}):** {binom_row['P(X = k)']:.4f} (P(X >= k) = {binom_row['P(X >= k)']:.4f})",
        f"- **Review-count IQR outliers (> {outliers['upper_bound']:.1f}):** {outliers['outlier_count']:,} ({outliers['outlier_percentage']:.2f}%)",
        f"- **Open vs. Closed (Welch t-test):** t = {hyp['T-statistic']:.4f}, p = {hyp['P-value (formatted)']}, pooled Cohen's d = {hyp['Cohens d (pooled)']:.4f} ({hyp['Effect magnitude']})",
        "",
        "> **Methodological Note:** Yelp star ratings are user-generated aggregates subject to selection bias and review-volume effects. Hypothesis-test significance at large sample sizes does not imply practical importance, and correlations/regression models do not establish causation.",
        "",
    ]

    if results.get("regression_results") is not None:
        reg = results["regression_results"]
        best = reg["metrics"].iloc[0]
        lines.extend(
            [
                "## Associational Regression Summary",
                "",
                f"- **Best model:** {best['Model']}",
                f"- **Test R²:** {best['Test_R2']:.4f} (Adjusted R² = {best['Test_Adjusted_R2']:.4f})",
                f"- **Test RMSE / MAE:** {best['Test_RMSE']:.4f} / {best['Test_MAE']:.4f}",
                "",
            ]
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_analysis(config: AnalysisConfig) -> dict[str, Any]:
    """Execute the complete reproducible analysis pipeline and persist outputs."""
    np.random.seed(config.random_seed)
    logger.info("Starting Yelp restaurant analysis (seed=%d).", config.random_seed)

    # 1. Ingestion & cleaning
    raw_df = load_raw_data(config.input_path, chunk_size=config.chunk_size)
    restaurants, cleaning_log = clean_restaurant_data(raw_df, return_log=True)

    # 2. Optional multi-table integration (reviews, tips, check-ins)
    reviews_df = (
        load_dataset(config.reviews_path, chunk_size=config.chunk_size)
        if config.reviews_path
        else None
    )
    tips_df = (
        load_dataset(config.tips_path, chunk_size=config.chunk_size)
        if config.tips_path
        else None
    )
    checkins_df = (
        load_dataset(config.checkins_path, chunk_size=config.chunk_size)
        if config.checkins_path
        else None
    )
    join_audits = []
    if any(t is not None for t in (reviews_df, tips_df, checkins_df)):
        restaurants, join_audits = integrate_business_tables(
            restaurants, reviews=reviews_df, tips=tips_df, checkins=checkins_df
        )

    ratings = restaurants["stars"]

    # 3. Data quality report
    dq_report = build_data_quality_report(raw_df, restaurants, cleaning_log=cleaning_log)
    if join_audits:
        dq_report["join_audits"] = [a.to_dict() for a in join_audits]

    # 4. Descriptive & probability analysis
    descriptive_stats = compute_descriptive_statistics(ratings)
    rating_frequency = compute_rating_frequency(ratings)
    basic_probabilities = compute_basic_probabilities(
        ratings, confidence_level=config.confidence_level
    )
    city_probability = compute_city_probabilities(
        restaurants,
        min_group_size=config.min_group_size,
        confidence_level=config.confidence_level,
    )
    p_high = float((ratings >= 4).mean())
    binomial_results, binomial_pmf = compute_binomial_analysis(
        n=config.binom_n, k=config.binom_k, success_prob=p_high
    )
    confidence_interval = compute_confidence_interval(
        ratings, confidence_level=config.confidence_level
    )
    outliers_df, outlier_summary = detect_review_count_outliers(restaurants)
    state_summary = compute_state_summary(restaurants, min_group_size=config.min_group_size)
    category_summary = compute_category_summary(
        restaurants, top_n=config.top_categories, min_group_size=config.min_group_size
    )
    price_summary = compute_price_summary(restaurants)
    popularity_summary = compute_popularity_segments(restaurants)
    review_time_series = (
        compute_review_time_series(reviews_df) if reviews_df is not None else None
    )

    # 5. Correlation analysis
    correlation_results, corr_data = compute_correlations(
        restaurants, confidence_level=config.confidence_level
    )
    correlation_matrix = compute_correlation_matrix(restaurants, method="spearman")

    # 6. Hypothesis tests & multiple-comparison corrections
    hypothesis_results, group_open, group_closed = run_open_closed_ttest(
        restaurants, alpha=config.alpha
    )
    high_low_test = run_high_vs_low_review_test(restaurants, alpha=config.alpha)
    state_variance_test = run_group_variance_test(
        restaurants, group_col="state", min_group_size=config.min_group_size, alpha=config.alpha
    )
    price_variance_test = run_group_variance_test(
        restaurants, group_col="price_range", min_group_size=config.min_group_size, alpha=config.alpha
    )
    attribute_results = run_attribute_comparisons(
        restaurants, min_group_size=config.min_group_size, alpha=config.alpha
    )
    category_tests = run_category_comparisons(
        restaurants,
        top_n=config.top_categories,
        min_group_size=config.min_group_size,
        alpha=config.alpha,
    )

    # 7. Optional associational regression modeling
    regression_results = (
        run_rating_regression(restaurants, random_seed=config.random_seed)
        if config.run_regression
        else None
    )

    # 8. Persist outputs
    config.tables_dir.mkdir(parents=True, exist_ok=True)
    config.reports_dir.mkdir(parents=True, exist_ok=True)

    descriptive_stats.to_csv(config.tables_dir / "descriptive_statistics.csv", index=False)
    rating_frequency.to_csv(config.tables_dir / "rating_frequency.csv", index=False)
    basic_probabilities.to_csv(config.tables_dir / "basic_probabilities.csv", index=False)
    city_probability.to_csv(config.tables_dir / "city_probability.csv", index=False)
    binomial_results.to_csv(config.tables_dir / "binomial_results.csv", index=False)
    binomial_pmf.to_csv(config.tables_dir / "binomial_pmf.csv", index=False)
    confidence_interval.to_csv(config.tables_dir / "confidence_interval.csv", index=False)
    correlation_results.to_csv(config.tables_dir / "correlation_results.csv", index=False)
    hypothesis_results.to_csv(config.tables_dir / "hypothesis_test_results.csv", index=False)

    optional_tables: dict[str, pd.DataFrame | None] = {
        "correlation_matrix.csv": correlation_matrix if not correlation_matrix.empty else None,
        "state_summary.csv": state_summary,
        "category_summary.csv": category_summary if not category_summary.empty else None,
        "category_tests_fdr.csv": category_tests,
        "price_summary.csv": price_summary,
        "popularity_segments.csv": popularity_summary,
        "high_vs_low_review_test.csv": high_low_test,
        "state_variance_test.csv": state_variance_test,
        "price_variance_test.csv": price_variance_test,
        "attribute_tests_fdr.csv": attribute_results,
        "review_time_series.csv": review_time_series,
    }
    if regression_results is not None:
        optional_tables["regression_metrics.csv"] = regression_results["metrics"]
        optional_tables["regression_feature_importance.csv"] = regression_results[
            "feature_importance"
        ]
    if join_audits:
        optional_tables["join_audit.csv"] = pd.DataFrame([a.to_dict() for a in join_audits])

    for filename, table in optional_tables.items():
        if table is not None and not table.empty:
            table.to_csv(config.tables_dir / filename, index=False)

    # Save data-quality & outlier reports
    (config.reports_dir / "data_quality_report.json").write_text(
        json.dumps(dq_report, indent=2), encoding="utf-8"
    )
    (config.reports_dir / "data_quality_report.md").write_text(
        format_data_quality_markdown(dq_report), encoding="utf-8"
    )
    (config.reports_dir / "outlier_summary.json").write_text(
        json.dumps(outlier_summary, indent=2), encoding="utf-8"
    )

    if config.save_processed_data:
        restaurants.to_csv(config.output_dir / "cleaned_yelp_restaurants.csv", index=False)
        outliers_df.to_csv(config.output_dir / "review_count_outliers.csv", index=False)

    saved_figures: list[Path] = []
    if config.save_plots:
        saved_figures = generate_figures(
            restaurants=restaurants,
            ratings=ratings,
            frequency_table=rating_frequency,
            city_probability=city_probability,
            binom_pmf=binomial_pmf,
            binom_k=config.binom_k,
            corr_data=corr_data,
            corr_results=correlation_results,
            corr_matrix=correlation_matrix,
            outlier_summary=outlier_summary,
            group_open=group_open,
            group_closed=group_closed,
            hyp_results=hypothesis_results,
            state_summary=state_summary,
            category_summary=category_summary,
            price_summary=price_summary,
            attribute_results=attribute_results,
            popularity_summary=popularity_summary,
            regression_results=regression_results,
            figures_dir=config.figures_dir,
            min_group_size=config.min_group_size,
            alpha=config.alpha,
            max_plot_points=config.max_plot_points,
            random_seed=config.random_seed,
        )

    results: dict[str, Any] = {
        "raw_count": len(raw_df),
        "restaurant_count": len(restaurants),
        "cleaning_log": cleaning_log,
        "data_quality_report": dq_report,
        "join_audits": join_audits,
        "descriptive_statistics": descriptive_stats,
        "rating_frequency": rating_frequency,
        "basic_probabilities": basic_probabilities,
        "city_probability": city_probability,
        "binomial_results": binomial_results,
        "binomial_pmf": binomial_pmf,
        "confidence_interval": confidence_interval,
        "correlation_results": correlation_results,
        "correlation_matrix": correlation_matrix,
        "outlier_summary": outlier_summary,
        "hypothesis_test_results": hypothesis_results,
        "high_vs_low_review_test": high_low_test,
        "state_variance_test": state_variance_test,
        "price_variance_test": price_variance_test,
        "attribute_results": attribute_results,
        "category_summary": category_summary,
        "category_tests": category_tests,
        "price_summary": price_summary,
        "popularity_summary": popularity_summary,
        "state_summary": state_summary,
        "review_time_series": review_time_series,
        "regression_results": regression_results,
        "saved_figures": saved_figures,
        "tables_dir": config.tables_dir,
        "figures_dir": config.figures_dir,
        "reports_dir": config.reports_dir,
    }
    _write_executive_summary_markdown(results, config.reports_dir / "analysis_summary.md")
    logger.info(
        "Pipeline complete. Tables: %s | Reports: %s | Figures saved: %d",
        config.tables_dir,
        config.reports_dir,
        len(saved_figures),
    )
    return results
