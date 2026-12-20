#!/usr/bin/env python3
"""Probability and statistical analysis of Yelp restaurant data.

Performs data cleaning, descriptive statistics, frequency distributions,
empirical and conditional probabilities, binomial modeling, confidence
interval estimation, correlation analysis, IQR outlier detection,
Welch's two-sample t-test (open vs. closed restaurants), and state-level
aggregation, exporting summary tables and publication-ready charts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import binom

REQUIRED_COLUMNS = frozenset(
    {"business_id", "stars", "review_count", "categories", "city", "is_open"}
)
DEFAULT_INPUT = Path("restaurants.csv")
DEFAULT_OUTPUT_DIR = Path("results")
DEFAULT_MIN_GROUP_SIZE = 30
DEFAULT_BINOM_N = 10
DEFAULT_BINOM_K = 7
DEFAULT_ALPHA = 0.05

PALETTE = {
    "primary": "#2563EB",
    "secondary": "#0F766E",
    "accent": "#D97706",
    "danger": "#DC2626",
    "muted": "#64748B",
}


@dataclass(frozen=True)
class AnalysisConfig:
    """Configuration options controlling the analysis pipeline."""

    input_path: Path = DEFAULT_INPUT
    output_dir: Path = DEFAULT_OUTPUT_DIR
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE
    binom_n: int = DEFAULT_BINOM_N
    binom_k: int = DEFAULT_BINOM_K
    alpha: float = DEFAULT_ALPHA
    confidence_level: float = 0.95
    save_plots: bool = True


def configure_plot_style() -> None:
    """Apply a consistent, clean visual theme to all matplotlib figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_raw_data(csv_path: Path) -> pd.DataFrame:
    """Load the raw CSV with a Python-parser fallback and validate schema."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {csv_path}. "
            "Place restaurants.csv in the project root or pass --input <path>."
        )

    try:
        df = pd.read_csv(csv_path)
    except pd.errors.ParserError as err:
        print(f"Standard C CSV parser failed ({err}). Retrying with Python parser...")
        df = pd.read_csv(csv_path, engine="python", on_bad_lines="warn")

    df.columns = df.columns.str.strip().str.lower()

    # Drop spurious index columns saved during earlier CSV exports.
    unnamed_cols = [col for col in df.columns if col.startswith("unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}. "
            f"Available columns: {df.columns.tolist()}"
        )

    return df


def clean_restaurant_data(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate businesses, coerce numeric types, and filter restaurants."""
    cleaned = df.drop_duplicates(subset="business_id").copy()

    cleaned["stars"] = pd.to_numeric(cleaned["stars"], errors="coerce")
    cleaned["review_count"] = pd.to_numeric(cleaned["review_count"], errors="coerce")

    cleaned = cleaned.dropna(subset=["stars"])
    cleaned = cleaned[cleaned["stars"].between(1, 5)].copy()

    is_restaurant = (
        cleaned["categories"]
        .fillna("")
        .str.contains("Restaurants", case=False, regex=False)
    )
    restaurants = cleaned.loc[is_restaurant].copy()
    restaurants = restaurants.drop_duplicates(subset="business_id").reset_index(
        drop=True
    )

    if restaurants.empty:
        raise ValueError(
            "No restaurant records found after filtering the 'categories' column."
        )

    return restaurants


def compute_descriptive_statistics(ratings: pd.Series) -> pd.DataFrame:
    """Compute central tendency, dispersion, quartile, and shape metrics."""
    q1 = float(ratings.quantile(0.25))
    q2 = float(ratings.quantile(0.50))
    q3 = float(ratings.quantile(0.75))
    mode_values = ratings.mode().tolist()
    mode_display = float(mode_values[0]) if len(mode_values) == 1 else mode_values

    rows = [
        ("Count", int(len(ratings))),
        ("Mean", float(ratings.mean())),
        ("Median", float(ratings.median())),
        ("Mode", mode_display),
        ("Minimum", float(ratings.min())),
        ("Maximum", float(ratings.max())),
        ("Range", float(ratings.max() - ratings.min())),
        ("Population variance", float(ratings.var(ddof=0))),
        ("Sample variance", float(ratings.var(ddof=1))),
        ("Population standard deviation", float(ratings.std(ddof=0))),
        ("Sample standard deviation", float(ratings.std(ddof=1))),
        ("First quartile (Q1)", q1),
        ("Second quartile (Q2)", q2),
        ("Third quartile (Q3)", q3),
        ("Interquartile range (IQR)", q3 - q1),
        ("Skewness", float(ratings.skew())),
        ("Kurtosis (excess)", float(ratings.kurtosis())),
    ]
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


def compute_rating_frequency(ratings: pd.Series) -> pd.DataFrame:
    """Build a frequency and percentage table for each star rating."""
    counts = ratings.value_counts().sort_index()
    table = pd.DataFrame(
        {
            "Rating": counts.index.astype(float),
            "Frequency": counts.values.astype(int),
            "Percentage": (counts.values / len(ratings)) * 100.0,
        }
    )
    return table.reset_index(drop=True)


def compute_basic_probabilities(ratings: pd.Series) -> pd.DataFrame:
    """Calculate empirical probabilities for key rating thresholds."""
    events = [
        ("Rating >= 4 stars", float((ratings >= 4).mean())),
        ("Rating < 3 stars", float((ratings < 3).mean())),
        ("Rating = 5 stars", float((ratings == 5).mean())),
        ("Rating <= 3 stars", float((ratings <= 3).mean())),
    ]
    return pd.DataFrame(
        [
            {"Event": label, "Probability": prob, "Percentage": prob * 100.0}
            for label, prob in events
        ]
    )


def compute_city_probabilities(
    restaurants: pd.DataFrame, min_group_size: int = DEFAULT_MIN_GROUP_SIZE
) -> pd.DataFrame:
    """Compute conditional probability P(rating >= 4 | city) for eligible cities."""
    city_data = restaurants.dropna(subset=["city"]).copy()
    city_data["high_rating"] = (city_data["stars"] >= 4).astype(int)

    summary = (
        city_data.groupby("city", as_index=False)
        .agg(
            total_restaurants=("stars", "size"),
            high_rated=("high_rating", "sum"),
        )
        .query("total_restaurants >= @min_group_size")
        .copy()
    )
    summary["probability_high"] = summary["high_rated"] / summary["total_restaurants"]
    summary["percentage_high"] = summary["probability_high"] * 100.0
    summary = summary.sort_values(
        ["probability_high", "total_restaurants"], ascending=[False, False]
    ).reset_index(drop=True)
    return summary


def compute_binomial_analysis(
    n: int, k: int, success_prob: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the binomial PMF for X ~ Binomial(n, p) and highlight P(X = k)."""
    prob_exact_k = float(binom.pmf(k, n, success_prob))
    prob_at_least_k = float(binom.sf(k - 1, n, success_prob))

    result = pd.DataFrame(
        [
            {
                "Number of trials (n)": n,
                "Required successes (k)": k,
                "Success probability (p)": success_prob,
                "P(X = k)": prob_exact_k,
                "P(X >= k)": prob_at_least_k,
            }
        ]
    )

    x_values = np.arange(0, n + 1)
    pmf_table = pd.DataFrame(
        {
            "successes": x_values,
            "probability": binom.pmf(x_values, n, success_prob),
        }
    )
    return result, pmf_table


def compute_confidence_interval(
    ratings: pd.Series, confidence_level: float = 0.95
) -> pd.DataFrame:
    """Calculate the Student's t confidence interval for the mean star rating."""
    n = len(ratings)
    mean = float(ratings.mean())
    se = float(stats.sem(ratings))

    if n < 2 or not np.isfinite(se):
        raise ValueError("Insufficient valid data to compute a confidence interval.")

    lower, upper = stats.t.interval(
        confidence=confidence_level, df=n - 1, loc=mean, scale=se
    )
    return pd.DataFrame(
        [
            {
                "Sample size": n,
                "Mean rating": mean,
                "Standard error": se,
                "Confidence level": confidence_level,
                "Lower bound": float(lower),
                "Upper bound": float(upper),
            }
        ]
    )


def compute_correlations(restaurants: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Pearson and Spearman correlations between stars and review_count."""
    corr_data = restaurants[["stars", "review_count"]].dropna()
    if len(corr_data) < 2:
        raise ValueError("Not enough valid rows to compute correlations.")

    pearson_r, pearson_p = stats.pearsonr(corr_data["stars"], corr_data["review_count"])
    spearman_r, spearman_p = stats.spearmanr(
        corr_data["stars"], corr_data["review_count"]
    )

    results = pd.DataFrame(
        [
            {
                "Method": "Pearson",
                "Correlation coefficient": float(pearson_r),
                "P-value": float(pearson_p),
                "Records": int(len(corr_data)),
            },
            {
                "Method": "Spearman",
                "Correlation coefficient": float(spearman_r),
                "P-value": float(spearman_p),
                "Records": int(len(corr_data)),
            },
        ]
    )
    return results, corr_data


def detect_review_count_outliers(
    restaurants: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Detect review-count outliers using the standard 1.5 * IQR rule."""
    counts = restaurants["review_count"].dropna()
    if counts.empty:
        raise ValueError("No valid review counts available for outlier detection.")

    q1 = float(counts.quantile(0.25))
    q3 = float(counts.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = restaurants["review_count"].notna() & (
        (restaurants["review_count"] < lower_bound)
        | (restaurants["review_count"] > upper_bound)
    )
    outliers_df = restaurants.loc[outlier_mask].copy()

    summary: dict[str, float | int] = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outlier_count": int(len(outliers_df)),
        "total_valid": int(len(counts)),
        "outlier_percentage": float(len(outliers_df) / len(counts) * 100.0),
    }
    return outliers_df, summary


def run_open_closed_ttest(
    restaurants: pd.DataFrame, alpha: float = DEFAULT_ALPHA
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Compare ratings of open vs. closed restaurants with Welch's t-test."""
    open_data = restaurants.dropna(subset=["is_open", "stars"]).copy()
    normalized = open_data["is_open"].astype(str).str.strip().str.lower()

    group_open = open_data.loc[normalized.isin(["1", "true"]), "stars"]
    group_closed = open_data.loc[normalized.isin(["0", "false"]), "stars"]

    if len(group_open) < 2 or len(group_closed) < 2:
        raise ValueError("Not enough observations in both open and closed groups.")

    t_stat, p_value = stats.ttest_ind(
        group_open, group_closed, equal_var=False, nan_policy="omit"
    )

    # Pooled SD (Cohen's d) contextualizes statistical vs. practical significance.
    pooled_var = (group_open.var(ddof=1) + group_closed.var(ddof=1)) / 2.0
    cohens_d = (
        float((group_open.mean() - group_closed.mean()) / np.sqrt(pooled_var))
        if pooled_var > 0
        else 0.0
    )

    decision = "Reject H0" if p_value < alpha else "Fail to reject H0"
    results = pd.DataFrame(
        [
            {
                "Open sample size": int(len(group_open)),
                "Closed sample size": int(len(group_closed)),
                "Open mean": float(group_open.mean()),
                "Closed mean": float(group_closed.mean()),
                "Mean difference": float(group_open.mean() - group_closed.mean()),
                "Cohens d": cohens_d,
                "T-statistic": float(t_stat),
                "P-value": float(p_value),
                "Alpha": alpha,
                "Decision": decision,
            }
        ]
    )
    return results, group_open, group_closed


def compute_state_summary(
    restaurants: pd.DataFrame, min_group_size: int = DEFAULT_MIN_GROUP_SIZE
) -> pd.DataFrame | None:
    """Aggregate restaurant count, rating, and review stats by state."""
    if "state" not in restaurants.columns:
        return None

    summary = (
        restaurants.dropna(subset=["state"])
        .groupby("state", as_index=False)
        .agg(
            restaurant_count=("business_id", "count"),
            average_rating=("stars", "mean"),
            median_rating=("stars", "median"),
            average_review_count=("review_count", "mean"),
        )
        .query("restaurant_count >= @min_group_size")
        .sort_values("average_rating", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def _finalize_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def generate_figures(
    restaurants: pd.DataFrame,
    ratings: pd.Series,
    frequency_table: pd.DataFrame,
    city_probability: pd.DataFrame,
    binom_pmf: pd.DataFrame,
    binom_k: int,
    corr_data: pd.DataFrame,
    group_open: pd.Series,
    group_closed: pd.Series,
    state_summary: pd.DataFrame | None,
    figures_dir: Path,
) -> list[Path]:
    """Generate and save all analysis visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    configure_plot_style()
    saved: list[Path] = []

    # 1. Rating histogram (0.5-star bins matching Yelp's rating granularity)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.hist(
        ratings,
        bins=np.arange(0.75, 5.5, 0.5),
        color=PALETTE["primary"],
        edgecolor="white",
        linewidth=1.0,
    )
    ax.axvline(
        ratings.mean(),
        color=PALETTE["danger"],
        linestyle="--",
        linewidth=1.6,
        label=f"Mean = {ratings.mean():.2f}",
    )
    ax.axvline(
        ratings.median(),
        color=PALETTE["accent"],
        linestyle=":",
        linewidth=1.8,
        label=f"Median = {ratings.median():.2f}",
    )
    ax.set_xticks(np.arange(1.0, 5.5, 0.5))
    ax.set_xlabel("Star Rating")
    ax.set_ylabel("Number of Restaurants")
    ax.set_title("Distribution of Yelp Restaurant Ratings")
    ax.legend()
    out = figures_dir / "rating_histogram.png"
    _finalize_figure(fig, out)
    saved.append(out)

    # 2. Rating frequency percentage bar chart
    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars = ax.bar(
        frequency_table["Rating"].astype(str),
        frequency_table["Percentage"],
        color=PALETTE["secondary"],
        edgecolor="white",
    )
    for bar, pct in zip(bars, frequency_table["Percentage"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xlabel("Star Rating")
    ax.set_ylabel("Percentage of Restaurants (%)")
    ax.set_title("Restaurant Rating Frequency Distribution")
    ax.set_ylim(0, frequency_table["Percentage"].max() * 1.15)
    out = figures_dir / "rating_frequency_chart.png"
    _finalize_figure(fig, out)
    saved.append(out)

    # 3. Rating boxplot
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    sns.boxplot(x=ratings, color=PALETTE["primary"], ax=ax, width=0.5)
    ax.set_xticks(np.arange(1.0, 5.5, 0.5))
    ax.set_xlabel("Star Rating")
    ax.set_title("Boxplot of Restaurant Ratings")
    out = figures_dir / "rating_boxplot.png"
    _finalize_figure(fig, out)
    saved.append(out)

    # 4. Top 10 cities by P(rating >= 4 | city)
    top_cities = city_probability.head(10).sort_values("percentage_high")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(
        top_cities["city"], top_cities["percentage_high"], color=PALETTE["secondary"]
    )
    for bar, (_, row) in zip(bars, top_cities.iterrows()):
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{row['percentage_high']:.1f}% (n={int(row['total_restaurants'])})",
            va="center",
            fontsize=9,
        )
    ax.set_xlabel("High-Rated Restaurants (Rating >= 4 Stars) [%]")
    ax.set_ylabel("City")
    ax.set_title("Top 10 Cities by Probability of High-Rated Restaurants (n >= 30)")
    ax.set_xlim(0, max(top_cities["percentage_high"].max() * 1.28, 100))
    out = figures_dir / "city_probability_chart.png"
    _finalize_figure(fig, out)
    saved.append(out)

    # 5. Binomial distribution PMF
    fig, ax = plt.subplots(figsize=(8.5, 5))
    colors = [
        PALETTE["accent"] if k == binom_k else PALETTE["primary"]
        for k in binom_pmf["successes"]
    ]
    bars = ax.bar(
        binom_pmf["successes"],
        binom_pmf["probability"],
        color=colors,
        edgecolor="white",
    )
    for bar, prob in zip(bars, binom_pmf["probability"]):
        if prob >= 0.01:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.004,
                f"{prob:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    ax.set_xticks(binom_pmf["successes"])
    ax.set_xlabel("Number of High-Rated Restaurants (k)")
    ax.set_ylabel("Probability P(X = k)")
    n_trials = int(binom_pmf["successes"].max())
    ax.set_title(
        f"Binomial Distribution (n = {n_trials}; highlighted: k = {binom_k})"
    )
    out = figures_dir / "binomial_distribution.png"
    _finalize_figure(fig, out)
    saved.append(out)

    # 6. Correlation scatterplot (rating vs review count, symlog x-axis)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.scatterplot(
        data=corr_data,
        x="review_count",
        y="stars",
        alpha=0.25,
        s=18,
        color=PALETTE["primary"],
        edgecolor="none",
        ax=ax,
    )
    ax.set_xscale("symlog")
    ax.set_xlabel("Review Count (symlog scale)")
    ax.set_ylabel("Star Rating")
    ax.set_title("Restaurant Ratings vs. Review Counts")
    out = figures_dir / "rating_review_correlation.png"
    _finalize_figure(fig, out)
    saved.append(out)

    # 7. Review-count boxplot for outlier detection
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    sns.boxplot(
        x=restaurants["review_count"].dropna(),
        color=PALETTE["accent"],
        ax=ax,
        fliersize=2.5,
    )
    ax.set_xscale("symlog")
    ax.set_xlabel("Review Count (symlog scale)")
    ax.set_title("Outlier Detection in Restaurant Review Counts")
    out = figures_dir / "review_count_boxplot.png"
    _finalize_figure(fig, out)
    saved.append(out)

    # 8. Open vs. closed restaurant rating comparison
    comp_df = pd.DataFrame(
        {
            "Status": (["Open"] * len(group_open)) + (["Closed"] * len(group_closed)),
            "Rating": pd.concat([group_open, group_closed], ignore_index=True),
        }
    )
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.boxplot(
        data=comp_df,
        x="Status",
        y="Rating",
        hue="Status",
        palette={"Open": PALETTE["secondary"], "Closed": PALETTE["muted"]},
        legend=False,
        width=0.5,
        ax=ax,
    )
    ax.set_ylabel("Star Rating")
    ax.set_xlabel("Operational Status")
    ax.set_title("Restaurant Ratings: Open vs. Closed Businesses")
    out = figures_dir / "open_closed_comparison.png"
    _finalize_figure(fig, out)
    saved.append(out)

    # 9. Average rating by state
    if state_summary is not None and not state_summary.empty:
        plot_states = state_summary.sort_values("average_rating")
        fig, ax = plt.subplots(figsize=(9, 5.5))
        bars = ax.barh(
            plot_states["state"],
            plot_states["average_rating"],
            color=PALETTE["primary"],
        )
        for bar, (_, row) in zip(bars, plot_states.iterrows()):
            ax.text(
                bar.get_width() + 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{row['average_rating']:.2f} (n={int(row['restaurant_count'])})",
                va="center",
                fontsize=9,
            )
        ax.set_xlabel("Average Star Rating")
        ax.set_ylabel("State / Province")
        ax.set_title("Average Restaurant Rating by State (n >= 30)")
        ax.set_xlim(0, plot_states["average_rating"].max() * 1.18)
        out = figures_dir / "state_rating_chart.png"
        _finalize_figure(fig, out)
        saved.append(out)

    return saved


def run_analysis(config: AnalysisConfig) -> dict[str, Any]:
    """Execute the full statistical analysis pipeline and write outputs."""
    raw_df = load_raw_data(config.input_path)
    restaurants = clean_restaurant_data(raw_df)
    ratings = restaurants["stars"]

    descriptive_stats = compute_descriptive_statistics(ratings)
    rating_frequency = compute_rating_frequency(ratings)
    basic_probabilities = compute_basic_probabilities(ratings)
    city_probability = compute_city_probabilities(restaurants, config.min_group_size)

    p_high = float((ratings >= 4).mean())
    binomial_results, binomial_pmf = compute_binomial_analysis(
        n=config.binom_n, k=config.binom_k, success_prob=p_high
    )
    confidence_interval = compute_confidence_interval(
        ratings, confidence_level=config.confidence_level
    )
    correlation_results, corr_data = compute_correlations(restaurants)
    outliers_df, outlier_summary = detect_review_count_outliers(restaurants)
    hypothesis_results, group_open, group_closed = run_open_closed_ttest(
        restaurants, alpha=config.alpha
    )
    state_summary = compute_state_summary(restaurants, config.min_group_size)

    # Save structured outputs
    tables_dir = config.output_dir / "tables"
    figures_dir = config.output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)

    descriptive_stats.to_csv(tables_dir / "descriptive_statistics.csv", index=False)
    rating_frequency.to_csv(tables_dir / "rating_frequency.csv", index=False)
    basic_probabilities.to_csv(tables_dir / "basic_probabilities.csv", index=False)
    city_probability.to_csv(tables_dir / "city_probability.csv", index=False)
    binomial_results.to_csv(tables_dir / "binomial_results.csv", index=False)
    confidence_interval.to_csv(tables_dir / "confidence_interval.csv", index=False)
    correlation_results.to_csv(tables_dir / "correlation_results.csv", index=False)
    hypothesis_results.to_csv(tables_dir / "hypothesis_test_results.csv", index=False)
    if state_summary is not None:
        state_summary.to_csv(tables_dir / "state_summary.csv", index=False)

    # Save larger derived datasets directly in output_dir (gitignored by default)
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
            group_open=group_open,
            group_closed=group_closed,
            state_summary=state_summary,
            figures_dir=figures_dir,
        )

    return {
        "raw_count": len(raw_df),
        "restaurant_count": len(restaurants),
        "descriptive_statistics": descriptive_stats,
        "rating_frequency": rating_frequency,
        "basic_probabilities": basic_probabilities,
        "city_probability": city_probability,
        "binomial_results": binomial_results,
        "binomial_pmf": binomial_pmf,
        "confidence_interval": confidence_interval,
        "correlation_results": correlation_results,
        "outlier_summary": outlier_summary,
        "hypothesis_test_results": hypothesis_results,
        "state_summary": state_summary,
        "saved_figures": saved_figures,
        "tables_dir": tables_dir,
        "figures_dir": figures_dir,
    }


def parse_args() -> AnalysisConfig:
    """Parse CLI arguments into an AnalysisConfig instance."""
    parser = argparse.ArgumentParser(
        description="Run probability and statistical analysis on Yelp restaurant data."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to raw Yelp restaurants CSV (default: restaurants.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write tables and figures (default: results).",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=DEFAULT_MIN_GROUP_SIZE,
        help="Minimum restaurant count per city/state group (default: 30).",
    )
    parser.add_argument(
        "--binom-n",
        type=int,
        default=DEFAULT_BINOM_N,
        help="Number of trials for the binomial distribution (default: 10).",
    )
    parser.add_argument(
        "--binom-k",
        type=int,
        default=DEFAULT_BINOM_K,
        help="Target successes for P(X = k) (default: 7).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Significance level for hypothesis testing (default: 0.05).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG charts.",
    )
    args = parser.parse_args()

    return AnalysisConfig(
        input_path=args.input,
        output_dir=args.output_dir,
        min_group_size=args.min_group_size,
        binom_n=args.binom_n,
        binom_k=args.binom_k,
        alpha=args.alpha,
        save_plots=not args.no_plots,
    )


def print_summary(results: dict[str, Any]) -> None:
    """Print a concise console report of the key statistical findings."""
    ci = results["confidence_interval"].iloc[0]
    binom_row = results["binomial_results"].iloc[0]
    hyp = results["hypothesis_test_results"].iloc[0]
    outliers = results["outlier_summary"]

    print(
        f"Loaded {results['raw_count']:,} businesses -> "
        f"{results['restaurant_count']:,} restaurant records."
    )
    print(f"95% CI for mean rating: {ci['Mean rating']:.4f} "
          f"[{ci['Lower bound']:.4f}, {ci['Upper bound']:.4f}]")
    print(
        f"Binomial P(X = {int(binom_row['Required successes (k)'])} | "
        f"n = {int(binom_row['Number of trials (n)'])}, "
        f"p = {binom_row['Success probability (p)']:.4f}) = "
        f"{binom_row['P(X = k)']:.4f}"
    )
    print(
        f"Review-count outliers (IQR > {outliers['upper_bound']:.1f}): "
        f"{outliers['outlier_count']:,} ({outliers['outlier_percentage']:.2f}%)"
    )
    print(
        f"Welch t-test (open vs. closed): t = {hyp['T-statistic']:.4f}, "
        f"p = {hyp['P-value']:.6g}, d = {hyp['Cohens d']:.4f} -> {hyp['Decision']}"
    )
    print(f"Saved summary tables to: {results['tables_dir']}")
    if results["saved_figures"]:
        print(f"Saved {len(results['saved_figures'])} figures to: {results['figures_dir']}")


def main() -> None:
    config = parse_args()
    results = run_analysis(config)
    print_summary(results)


if __name__ == "__main__":
    main()
