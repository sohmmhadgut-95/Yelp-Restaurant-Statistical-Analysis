"""Publication-ready matplotlib/seaborn charts for Yelp restaurant analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from yelp_analysis.data.cleaning import parse_category_tokens
from yelp_analysis.utils.config import (
    DEFAULT_MIN_GROUP_SIZE,
    DEFAULT_RANDOM_SEED,
    GENERIC_CATEGORY_TOKENS,
    PALETTE,
)


def configure_plot_style() -> None:
    """Apply a clean, consistent, publication-friendly visual theme."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 200,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.titlepad": 12,
            "axes.labelsize": 10.5,
            "axes.labelcolor": "#1E293B",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def _finalize_figure(fig: plt.Figure, path: Path) -> Path:
    """Tighten layout, save at high resolution, and close the figure."""
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _add_subtitle(ax: plt.Axes, title: str, subtitle: str) -> None:
    """Place a clean bold title and subtle gray subtitle."""
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=22, color="#0F172A")
    ax.text(
        0.0,
        1.02,
        subtitle,
        transform=ax.transAxes,
        fontsize=9.2,
        color=PALETTE["muted"],
        ha="left",
        va="bottom",
    )


def _apply_positive_log_x(ax: plt.Axes, values: pd.Series) -> None:
    """Apply a clean positive log/symlog x-axis without wasted negative space."""
    positive = values[values > 0]
    if len(positive) == 0:
        return
    has_zero = bool((values == 0).any())
    if has_zero:
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_xlim(left=0)
    else:
        ax.set_xscale("log")
        ax.set_xlim(left=max(0.8, float(positive.min()) * 0.8))
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))


def plot_rating_histogram(ratings: pd.Series, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.hist(
        ratings,
        bins=np.arange(0.75, 5.5, 0.5),
        color=PALETTE["primary"],
        edgecolor="white",
        linewidth=1.1,
        alpha=0.92,
    )
    mean_val = float(ratings.mean())
    median_val = float(ratings.median())
    ax.axvline(mean_val, color=PALETTE["danger"], linestyle="--", linewidth=1.8,
               label=f"Mean = {mean_val:.2f}")
    ax.axvline(median_val, color=PALETTE["accent"], linestyle=":", linewidth=2.0,
               label=f"Median = {median_val:.2f}")
    ax.set_xticks(np.arange(1.0, 5.5, 0.5))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Star Rating (0.5-star increments)")
    ax.set_ylabel("Number of Restaurants")
    _add_subtitle(
        ax,
        "Distribution of Yelp Restaurant Star Ratings",
        f"n = {len(ratings):,} unique restaurants  |  SD = {ratings.std(ddof=1):.2f}  |  Skew = {ratings.skew():.2f}",
    )
    ax.legend(loc="upper left")
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_rating_frequency(frequency_table: pd.DataFrame, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars = ax.bar(
        frequency_table["Rating"].astype(str),
        frequency_table["Percentage"],
        color=PALETTE["secondary"],
        edgecolor="white",
        width=0.72,
    )
    for bar, pct in zip(bars, frequency_table["Percentage"], strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#1E293B",
        )
    ax.set_xlabel("Star Rating")
    ax.set_ylabel("Share of Restaurants (%)")
    ax.set_ylim(0, float(frequency_table["Percentage"].max()) * 1.18)
    _add_subtitle(
        ax,
        "Restaurant Rating Frequency Distribution",
        f"Total restaurants = {int(frequency_table['Frequency'].sum()):,}",
    )
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_rating_boxplot(ratings: pd.Series, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    sns.boxplot(x=ratings, color=PALETTE["primary"], ax=ax, width=0.48,
                flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.5})
    ax.set_xticks(np.arange(1.0, 5.5, 0.5))
    ax.set_xlabel("Star Rating")
    q1, med, q3 = float(ratings.quantile(0.25)), float(ratings.median()), float(ratings.quantile(0.75))
    _add_subtitle(
        ax,
        "Spread and Quartiles of Restaurant Ratings",
        f"Q1 = {q1:.2f}  |  Median = {med:.2f}  |  Q3 = {q3:.2f}  |  IQR = {q3 - q1:.2f}",
    )
    sns.despine(ax=ax, left=True)
    ax.set_yticks([])
    return _finalize_figure(fig, out_path)


def plot_city_probabilities(
    city_probability: pd.DataFrame, min_group_size: int, out_path: Path
) -> Path:
    top_cities = city_probability.head(10).sort_values("percentage_high").reset_index(drop=True)
    label_col = "city_label" if "city_label" in top_cities.columns else "city"
    has_ci = "ci_lower_pct" in top_cities.columns and "ci_upper_pct" in top_cities.columns

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    y_pos = np.arange(len(top_cities))
    ax.barh(
        y_pos,
        top_cities["percentage_high"],
        color=PALETTE["secondary"],
        alpha=0.9,
        height=0.66,
    )
    if has_ci:
        xerr_low = top_cities["percentage_high"] - top_cities["ci_lower_pct"]
        xerr_high = top_cities["ci_upper_pct"] - top_cities["percentage_high"]
        ax.errorbar(
            top_cities["percentage_high"],
            y_pos,
            xerr=[xerr_low.clip(lower=0), xerr_high.clip(lower=0)],
            fmt="none",
            ecolor="#0F172A",
            elinewidth=1.2,
            capsize=3,
            label="95% Wilson CI",
        )
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), frameon=True)

    for i, row in top_cities.iterrows():
        offset_x = (
            float(row["ci_upper_pct"]) + 1.2 if has_ci else float(row["percentage_high"]) + 1.0
        )
        ax.text(
            offset_x,
            i,
            f"{row['percentage_high']:.1f}% (n={int(row['total_restaurants']):,})",
            va="center",
            fontsize=8.6,
            color="#1E293B",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_cities[label_col])
    ax.set_xlabel("High-Rated Restaurants (Rating >= 4 Stars) [%]")
    ax.set_xlim(0, 108)
    _add_subtitle(
        ax,
        f"Top 10 Cities by P(Rating >= 4 | City)  (n >= {min_group_size})",
        "Error bars show 95% Wilson score CIs—smaller cities carry wider uncertainty.",
    )
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_binomial_distribution(
    binom_pmf: pd.DataFrame, binom_k: int, out_path: Path
) -> Path:
    n_trials = int(binom_pmf["successes"].max())
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    colors = [
        PALETTE["accent"] if int(k) == binom_k else PALETTE["primary"]
        for k in binom_pmf["successes"]
    ]
    bars = ax.bar(
        binom_pmf["successes"], binom_pmf["probability"], color=colors, edgecolor="white", width=0.72
    )
    for bar, prob in zip(bars, binom_pmf["probability"], strict=True):
        if prob >= 0.01:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.004,
                f"{prob:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.4,
                color="#1E293B",
            )
    ax.set_xticks(binom_pmf["successes"])
    ax.set_xlabel("Number of High-Rated Restaurants (k)")
    ax.set_ylabel("Probability P(X = k)")
    ax.set_ylim(0, float(binom_pmf["probability"].max()) * 1.18)
    _add_subtitle(
        ax,
        f"Binomial Model PMF (n = {n_trials}; highlighted: k = {binom_k})",
        "Models independent draws where success is a restaurant rated >= 4 stars.",
    )
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_rating_vs_review_count(
    corr_data: pd.DataFrame,
    corr_results: pd.DataFrame,
    out_path: Path,
    max_points: int = 20_000,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Path:
    """Plot rating vs. positive log-scaled review count with binned mean trendline."""
    positive = corr_data.loc[corr_data["review_count"] > 0].copy()
    if len(positive) > max_points:
        plot_sample = positive.sample(n=max_points, random_state=random_seed)
        sample_note = f"Showing {max_points:,} sampled of {len(positive):,} restaurants"
    else:
        plot_sample = positive
        sample_note = f"n = {len(positive):,} restaurants"

    # Subtle vertical jitter reveals density along Yelp's discrete 0.5-star grid.
    rng = np.random.default_rng(random_seed)
    jitter = rng.uniform(-0.11, 0.11, size=len(plot_sample))

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.scatter(
        plot_sample["review_count"],
        plot_sample["stars"] + jitter,
        alpha=0.14,
        s=10,
        color=PALETTE["primary"],
        edgecolors="none",
        rasterized=True,
    )

    # Overlay binned mean star rating across log-spaced review-count bins.
    if len(positive) >= 20:
        edges = np.geomspace(
            max(1.0, float(positive["review_count"].min())),
            float(positive["review_count"].max()),
            13,
        )
        positive["bin"] = pd.cut(positive["review_count"], bins=edges, include_lowest=True)
        binned = positive.groupby("bin", observed=True).agg(
            x=("review_count", "median"), y=("stars", "mean"), n=("stars", "size")
        )
        binned = binned.loc[binned["n"] >= 5]
        if not binned.empty:
            ax.plot(
                binned["x"],
                binned["y"],
                color=PALETTE["danger"],
                marker="o",
                linewidth=2.0,
                markersize=5,
                label="Binned mean rating",
            )
            ax.legend(loc="lower right")

    _apply_positive_log_x(ax, positive["review_count"])
    ax.set_yticks(np.arange(1.0, 5.5, 0.5))
    ax.set_ylim(0.7, 5.3)
    ax.set_xlabel("Review Count (log scale)")
    ax.set_ylabel("Star Rating (jittered for visibility)")

    sp_row = corr_results.loc[
        (corr_results["Method"] == "Spearman")
        & (corr_results["Pair"] == "stars vs. review_count")
    ]
    pr_row = corr_results.loc[
        (corr_results["Method"] == "Pearson")
        & (corr_results["Pair"] == "stars vs. review_count")
    ]
    stat_txt = sample_note
    if not sp_row.empty and not pr_row.empty:
        stat_txt += (
            f"  |  Pearson r = {pr_row.iloc[0]['Correlation coefficient']:.3f}"
            f"  |  Spearman ρ = {sp_row.iloc[0]['Correlation coefficient']:.3f}"
        )
    _add_subtitle(ax, "Restaurant Ratings vs. Review Counts", stat_txt)
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_review_count_boxplot(
    review_counts: pd.Series, outlier_summary: dict[str, Any], out_path: Path
) -> Path:
    counts = pd.to_numeric(review_counts, errors="coerce").dropna()
    counts_pos = counts[counts > 0]
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    sns.boxplot(
        x=counts_pos,
        color=PALETTE["accent"],
        ax=ax,
        width=0.5,
        flierprops={"marker": "o", "markersize": 2.3, "alpha": 0.35},
    )
    upper = float(outlier_summary["upper_bound"])
    if upper > 0:
        ax.axvline(upper, color=PALETTE["danger"], linestyle="--", linewidth=1.6,
                   label=f"IQR upper fence = {upper:,.0f}")
        ax.legend(loc="upper right")
    _apply_positive_log_x(ax, counts_pos)
    ax.set_xlabel("Review Count (log scale)")
    _add_subtitle(
        ax,
        "Outlier Detection in Restaurant Review Counts (Tukey 1.5 × IQR Rule)",
        f"Q1 = {outlier_summary['q1']:,.0f}  |  Median = {outlier_summary['median']:,.0f}  |  "
        f"Q3 = {outlier_summary['q3']:,.0f}  |  Outliers = {outlier_summary['outlier_count']:,} "
        f"({outlier_summary['outlier_percentage']:.1f}%)",
    )
    sns.despine(ax=ax, left=True)
    ax.set_yticks([])
    return _finalize_figure(fig, out_path)


def plot_open_closed_comparison(
    group_open: pd.Series,
    group_closed: pd.Series,
    hyp_results: pd.DataFrame,
    out_path: Path,
) -> Path:
    comp_df = pd.DataFrame(
        {
            "Status": (["Open"] * len(group_open)) + (["Closed"] * len(group_closed)),
            "Rating": pd.concat([group_open, group_closed], ignore_index=True),
        }
    )
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    sns.boxplot(
        data=comp_df,
        x="Status",
        y="Rating",
        hue="Status",
        palette={"Open": PALETTE["secondary"], "Closed": PALETTE["muted"]},
        legend=False,
        width=0.48,
        ax=ax,
    )
    # Mark group means with diamonds since medians can be identical.
    for i, grp in enumerate([group_open, group_closed]):
        m = float(grp.mean())
        ax.scatter([i], [m], color=PALETTE["danger"], marker="D", s=45, zorder=5,
                   label="Group mean" if i == 0 else None)
        ax.text(i + 0.27, m, f"μ = {m:.3f}\n(n={len(grp):,})", va="center", fontsize=8.8, color="#0F172A")

    ax.set_yticks(np.arange(1.0, 5.5, 0.5))
    ax.set_ylim(0.75, 5.25)
    ax.set_xlabel("Operational Status")
    ax.set_ylabel("Star Rating")
    ax.legend(loc="lower center")

    row = hyp_results.iloc[0]
    _add_subtitle(
        ax,
        "Star Ratings: Open vs. Closed Restaurants",
        f"Welch t = {row['T-statistic']:.2f}, p = {row['P-value (formatted)']}  |  "
        f"Cohen's d = {row['Cohens d (pooled)']:.3f} ({row['Effect magnitude']})",
    )
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_state_ratings(
    state_summary: pd.DataFrame, overall_mean: float, min_group_size: int, out_path: Path
) -> Path:
    plot_states = state_summary.sort_values("average_rating").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.2, max(4.5, 0.38 * len(plot_states) + 1.8)))
    bars = ax.barh(
        plot_states["state"], plot_states["average_rating"], color=PALETTE["primary"], alpha=0.9
    )
    ax.axvline(overall_mean, color=PALETTE["danger"], linestyle="--", linewidth=1.5,
               label=f"Overall mean = {overall_mean:.2f}")
    for bar, (_, row) in zip(bars, plot_states.iterrows(), strict=True):
        ax.text(
            bar.get_width() + 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{row['average_rating']:.2f} (n={int(row['restaurant_count']):,})",
            va="center",
            fontsize=8.6,
            color="#1E293B",
        )
    ax.set_xlabel("Average Star Rating (0–5 scale)")
    ax.set_ylabel("State / Province")
    ax.set_xlim(0, 5.15)
    ax.legend(loc="lower right")
    _add_subtitle(
        ax,
        f"Average Restaurant Rating by State / Province (n >= {min_group_size})",
        f"{len(plot_states)} eligible states/provinces shown on full 0–5 axis.",
    )
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_category_summary(
    category_summary: pd.DataFrame, overall_mean: float, out_path: Path
) -> Path:
    plot_df = category_summary.sort_values("average_rating").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.4, max(4.8, 0.36 * len(plot_df) + 1.8)))
    colors = [
        PALETTE["secondary"] if r >= overall_mean else PALETTE["muted"]
        for r in plot_df["average_rating"]
    ]
    bars = ax.barh(plot_df["category"], plot_df["average_rating"], color=colors, alpha=0.92)
    ax.axvline(overall_mean, color=PALETTE["danger"], linestyle="--", linewidth=1.5,
               label=f"Overall mean = {overall_mean:.2f}")
    for bar, (_, row) in zip(bars, plot_df.iterrows(), strict=True):
        ax.text(
            bar.get_width() + 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{row['average_rating']:.2f} (n={int(row['restaurant_count']):,})",
            va="center",
            fontsize=8.4,
            color="#1E293B",
        )
    ax.set_xlabel("Average Star Rating (0–5 scale)")
    ax.set_ylabel("Category / Cuisine")
    ax.set_xlim(0, 5.25)
    ax.legend(loc="lower right")
    _add_subtitle(
        ax,
        "Average Star Rating Across Top Restaurant Categories",
        "Businesses can carry multiple categories; generic labels ('Restaurants', 'Food') excluded.",
    )
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_category_boxplots(
    restaurants: pd.DataFrame, category_summary: pd.DataFrame, out_path: Path
) -> Path | None:
    cats = category_summary.head(10)["category"].tolist()
    if not cats:
        return None
    rows = []
    for row in restaurants.itertuples(index=False):
        toks = {t for t in parse_category_tokens(getattr(row, "categories", None)) if t.lower() not in GENERIC_CATEGORY_TOKENS}
        stars = getattr(row, "stars", np.nan)
        if pd.isna(stars):
            continue
        for c in cats:
            if c in toks:
                rows.append((c, float(stars)))
    if not rows:
        return None
    box_df = pd.DataFrame(rows, columns=["category", "stars"])
    order = category_summary.loc[category_summary["category"].isin(cats)].sort_values(
        "average_rating", ascending=False
    )["category"].tolist()

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    sns.boxplot(data=box_df, y="category", x="stars", order=order,
                color=PALETTE["primary"], width=0.58, ax=ax,
                flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.4})
    ax.set_xticks(np.arange(1.0, 5.5, 0.5))
    ax.set_xlabel("Star Rating")
    ax.set_ylabel("Category / Cuisine")
    _add_subtitle(
        ax,
        "Rating Distribution by Top Restaurant Category",
        "Ordered by mean rating; overlapping multi-label categories shown.",
    )
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_price_range(
    price_summary: pd.DataFrame, restaurants: pd.DataFrame, out_path: Path
) -> Path:
    working = restaurants.dropna(subset=["price_range", "stars"]).copy()
    working["price_range"] = working["price_range"].astype(int)
    label_map = dict(zip(price_summary["price_range"], price_summary["price_label"], strict=True))
    working["price_label"] = working["price_range"].map(label_map)
    order = price_summary["price_label"].tolist()

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    sns.boxplot(data=working, x="price_label", y="stars", order=order,
                color=PALETTE["primary"], width=0.5, ax=ax)
    for i, row in price_summary.iterrows():
        ax.scatter([i], [row["average_rating"]], color=PALETTE["danger"], marker="D", s=42, zorder=5,
                   label="Mean rating" if i == 0 else None)
        ax.text(i, 5.12, f"μ={row['average_rating']:.2f}\n(n={int(row['restaurant_count']):,})",
                ha="center", va="bottom", fontsize=8.4, color="#0F172A")
    ax.set_ylim(0.75, 5.65)
    ax.set_yticks(np.arange(1.0, 5.5, 0.5))
    # Prevent matplotlib from interpreting '$$'/'$$$' price labels as mathtext.
    for tick_label in ax.get_xticklabels():
        tick_label.set_parse_math(False)
    ax.set_xlabel("Yelp Price Tier")
    ax.set_ylabel("Star Rating")
    ax.legend(loc="lower right")
    _add_subtitle(
        ax,
        "Star Rating Distribution by Price Range",
        f"Subset with reported RestaurantsPriceRange2 attribute (n = {len(working):,}).",
    )
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_attribute_effects(attr_df: pd.DataFrame, alpha: float, out_path: Path) -> Path:
    plot_df = attr_df.sort_values("mean_diff").reset_index(drop=True)
    labels = (
        plot_df["attribute"]
        .str.replace("_", " ", regex=False)
        .str.title()
        .str.replace("Has Tv", "Has TV", regex=False)
    )
    colors = [
        PALETTE["secondary"] if (sig and diff > 0)
        else (PALETTE["danger"] if (sig and diff < 0) else PALETTE["muted"])
        for sig, diff in zip(plot_df["significant_fdr"], plot_df["mean_diff"], strict=True)
    ]

    fig, ax = plt.subplots(figsize=(9.0, max(4.2, 0.42 * len(plot_df) + 1.8)))
    bars = ax.barh(labels, plot_df["mean_diff"], color=colors, height=0.62)
    ax.axvline(0.0, color="#0F172A", linewidth=1.0)
    span = max(0.25, float(plot_df["mean_diff"].abs().max()) * 1.38)
    ax.set_xlim(-span, span)
    for bar, (_, row) in zip(bars, plot_df.iterrows(), strict=True):
        val = float(row["mean_diff"])
        ha = "left" if val >= 0 else "right"
        offset = span * 0.025 if val >= 0 else -span * 0.025
        star = "*" if row["significant_fdr"] else ""
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}{star} (d={row['cohens_d']:+.2f})",
                va="center", ha=ha, fontsize=8.3, color="#1E293B")
    ax.set_xlabel("Mean Rating Difference (Attribute = True minus False)")
    _add_subtitle(
        ax,
        "Rating Differences Associated with Business Attributes",
        f"* Significant after Benjamini–Hochberg FDR correction (q < {alpha}); observational only.",
    )
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8, "label": "Spearman ρ"},
        ax=ax,
    )
    _add_subtitle(
        ax,
        "Spearman Correlation Matrix of Restaurant Variables",
        "Non-parametric rank correlation; correlation does not imply causation.",
    )
    return _finalize_figure(fig, out_path)


def plot_geographic_distribution(
    restaurants: pd.DataFrame,
    out_path: Path,
    max_points: int = 20_000,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Path | None:
    if not {"latitude", "longitude", "stars"}.issubset(restaurants.columns):
        return None
    geo = restaurants.dropna(subset=["latitude", "longitude", "stars"]).copy()
    if len(geo) < 10:
        return None
    if len(geo) > max_points:
        geo = geo.sample(n=max_points, random_state=random_seed)

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    sc = ax.scatter(
        geo["longitude"],
        geo["latitude"],
        c=geo["stars"],
        cmap="viridis",
        vmin=1.0,
        vmax=5.0,
        s=9,
        alpha=0.55,
        edgecolors="none",
        rasterized=True,
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("Star Rating")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    _add_subtitle(
        ax,
        "Geographic Distribution of Yelp Restaurants",
        f"Showing {len(geo):,} validated restaurant locations colored by star rating.",
    )
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def plot_popularity_tiers(popularity_df: pd.DataFrame, out_path: Path) -> Path:
    fig, ax1 = plt.subplots(figsize=(8.6, 5.0))
    x = np.arange(len(popularity_df))
    bars = ax1.bar(x, popularity_df["average_rating"], color=PALETTE["primary"], width=0.58,
                   label="Mean star rating")
    for bar, (_, row) in zip(bars, popularity_df.iterrows(), strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
                 f"{row['average_rating']:.2f}", ha="center", va="bottom", fontsize=9)
    ax1.set_ylim(0, 5.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [f"{r['popularity_tier']}\n({int(r['min_reviews']):,}–{int(r['max_reviews']):,} rev)"
         for _, r in popularity_df.iterrows()],
        fontsize=8.8,
    )
    ax1.set_ylabel("Average Star Rating (0–5 scale)", color=PALETTE["primary"])
    ax1.set_xlabel("Review-Count Quartile Tier")

    ax2 = ax1.twinx()
    ax2.plot(x, popularity_df["high_rated_pct"], color=PALETTE["accent"], marker="o",
             linewidth=2.0, markersize=6, label="High-rated share (%)")
    ax2.set_ylabel("Rated >= 4 Stars (%)", color=PALETTE["accent"])
    ax2.set_ylim(0, 100)
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    _add_subtitle(
        ax1,
        "Ratings Across Restaurant Popularity Quartiles",
        "Quartile cuts based on review count; full 0–5 and 0–100% scales shown.",
    )
    sns.despine(ax=ax1, right=False)
    sns.despine(ax=ax2, left=True, bottom=True)
    return _finalize_figure(fig, out_path)


def plot_regression_diagnostics(
    diagnostics_df: pd.DataFrame, best_model: str, out_path: Path
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))

    # Panel 1: Predicted vs Actual
    ax0 = axes[0]
    ax0.scatter(
        diagnostics_df["actual"],
        diagnostics_df["predicted"],
        alpha=0.22,
        s=12,
        color=PALETTE["primary"],
        edgecolors="none",
        rasterized=True,
    )
    ax0.plot([1, 5], [1, 5], color=PALETTE["danger"], linestyle="--", linewidth=1.5, label="Ideal fit")
    ax0.set_xlim(0.8, 5.2)
    ax0.set_ylim(0.8, 5.2)
    ax0.set_xlabel("Actual Star Rating")
    ax0.set_ylabel("Predicted Star Rating")
    ax0.set_title(f"Predicted vs. Actual ({best_model})", fontsize=11.5, fontweight="bold")
    ax0.legend(loc="upper left")
    sns.despine(ax=ax0)

    # Panel 2: Residuals vs Predicted
    ax1 = axes[1]
    ax1.scatter(
        diagnostics_df["predicted"],
        diagnostics_df["residual"],
        alpha=0.22,
        s=12,
        color=PALETTE["secondary"],
        edgecolors="none",
        rasterized=True,
    )
    ax1.axhline(0.0, color=PALETTE["danger"], linestyle="--", linewidth=1.5)
    ax1.set_xlabel("Predicted Star Rating")
    ax1.set_ylabel("Residual (Actual − Predicted)")
    ax1.set_title("Residuals vs. Fitted Values", fontsize=11.5, fontweight="bold")
    sns.despine(ax=ax1)

    fig.suptitle(
        "Regression Diagnostics — Test Set (Metadata Associations Only)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    return _finalize_figure(fig, out_path)


def plot_feature_importance(importance_df: pd.DataFrame, out_path: Path, top_k: int = 15) -> Path:
    top_df = importance_df.head(top_k).sort_values("importance").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.0, max(4.4, 0.34 * len(top_df) + 1.6)))
    ax.barh(top_df["feature"], top_df["importance"], color=PALETTE["purple"], alpha=0.88)
    ax.set_xlabel("Relative Importance (Random Forest Gini Reduction)")
    ax.set_ylabel("Feature")
    _add_subtitle(
        ax,
        f"Top {len(top_df)} Feature Importances — Random Forest Regressor",
        "Reflects predictive contribution within model, not causal impact on quality.",
    )
    sns.despine(ax=ax)
    return _finalize_figure(fig, out_path)


def generate_figures(
    *,
    restaurants: pd.DataFrame,
    ratings: pd.Series,
    frequency_table: pd.DataFrame,
    city_probability: pd.DataFrame,
    binom_pmf: pd.DataFrame,
    binom_k: int,
    corr_data: pd.DataFrame,
    corr_results: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    outlier_summary: dict[str, Any],
    group_open: pd.Series,
    group_closed: pd.Series,
    hyp_results: pd.DataFrame,
    state_summary: pd.DataFrame | None,
    category_summary: pd.DataFrame,
    price_summary: pd.DataFrame | None,
    attribute_results: pd.DataFrame | None,
    popularity_summary: pd.DataFrame | None,
    regression_results: dict[str, Any] | None,
    figures_dir: Path,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    alpha: float = 0.05,
    max_plot_points: int = 20_000,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> list[Path]:
    """Generate and save all applicable publication-ready visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    configure_plot_style()
    saved: list[Path] = []
    overall_mean = float(ratings.mean())

    saved.append(plot_rating_histogram(ratings, figures_dir / "rating_histogram.png"))
    saved.append(plot_rating_frequency(frequency_table, figures_dir / "rating_frequency_chart.png"))
    saved.append(plot_rating_boxplot(ratings, figures_dir / "rating_boxplot.png"))
    if not city_probability.empty:
        saved.append(
            plot_city_probabilities(
                city_probability, min_group_size, figures_dir / "city_probability_chart.png"
            )
        )
    saved.append(
        plot_binomial_distribution(binom_pmf, binom_k, figures_dir / "binomial_distribution.png")
    )
    saved.append(
        plot_rating_vs_review_count(
            corr_data,
            corr_results,
            figures_dir / "rating_review_correlation.png",
            max_points=max_plot_points,
            random_seed=random_seed,
        )
    )
    saved.append(
        plot_review_count_boxplot(
            restaurants["review_count"], outlier_summary, figures_dir / "review_count_boxplot.png"
        )
    )
    saved.append(
        plot_open_closed_comparison(
            group_open, group_closed, hyp_results, figures_dir / "open_closed_comparison.png"
        )
    )
    if state_summary is not None and not state_summary.empty:
        saved.append(
            plot_state_ratings(
                state_summary, overall_mean, min_group_size, figures_dir / "state_rating_chart.png"
            )
        )
    if not category_summary.empty:
        saved.append(
            plot_category_summary(
                category_summary, overall_mean, figures_dir / "category_rating_comparison.png"
            )
        )
        box_path = plot_category_boxplots(
            restaurants, category_summary, figures_dir / "category_rating_boxplot.png"
        )
        if box_path is not None:
            saved.append(box_path)
    if price_summary is not None and not price_summary.empty:
        saved.append(
            plot_price_range(price_summary, restaurants, figures_dir / "price_range_rating.png")
        )
    if attribute_results is not None and not attribute_results.empty:
        saved.append(
            plot_attribute_effects(attribute_results, alpha, figures_dir / "attribute_effects.png")
        )
    if not corr_matrix.empty:
        saved.append(plot_correlation_heatmap(corr_matrix, figures_dir / "correlation_heatmap.png"))
    geo_path = plot_geographic_distribution(
        restaurants,
        figures_dir / "geographic_distribution.png",
        max_points=max_plot_points,
        random_seed=random_seed,
    )
    if geo_path is not None:
        saved.append(geo_path)
    if popularity_summary is not None and not popularity_summary.empty:
        saved.append(plot_popularity_tiers(popularity_summary, figures_dir / "popularity_tiers.png"))
    if regression_results is not None:
        saved.append(
            plot_regression_diagnostics(
                regression_results["diagnostics"],
                regression_results["best_model"],
                figures_dir / "regression_diagnostics.png",
            )
        )
        saved.append(
            plot_feature_importance(
                regression_results["feature_importance"],
                figures_dir / "feature_importance.png",
            )
        )

    return saved
