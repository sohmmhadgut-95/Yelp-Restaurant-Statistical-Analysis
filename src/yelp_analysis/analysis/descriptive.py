"""Descriptive statistics, probability models, interval estimation, and segmentation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import binom

from yelp_analysis.data.cleaning import parse_category_tokens
from yelp_analysis.utils.config import (
    DEFAULT_CONFIDENCE_LEVEL,
    DEFAULT_MIN_GROUP_SIZE,
    DEFAULT_TOP_CATEGORIES,
    GENERIC_CATEGORY_TOKENS,
)


def wilson_confidence_interval(
    successes: int | np.ndarray | pd.Series,
    total: int | np.ndarray | pd.Series,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Wilson score confidence intervals for binomial proportions.

    More reliable than normal-approximation intervals for small samples or
    proportions close to 0 or 1.
    """
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence_level) / 2.0))
    k = np.asarray(successes, dtype=float)
    n = np.asarray(total, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_hat = k / n
        denom = 1.0 + (z**2) / n
        center = (p_hat + (z**2) / (2.0 * n)) / denom
        half_width = (
            z * np.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * n)) / n) / denom
        )
    lower = np.clip(center - half_width, 0.0, 1.0)
    upper = np.clip(center + half_width, 0.0, 1.0)
    return lower, upper


def compute_descriptive_statistics(ratings: pd.Series) -> pd.DataFrame:
    """Compute central tendency, dispersion, quartile, and shape metrics."""
    clean = pd.to_numeric(ratings, errors="coerce").dropna()
    if clean.empty:
        raise ValueError("Cannot compute descriptive statistics on an empty series.")

    q1 = float(clean.quantile(0.25))
    q2 = float(clean.quantile(0.50))
    q3 = float(clean.quantile(0.75))
    mode_values = clean.mode().tolist()
    mode_display: float | list[float] = (
        float(mode_values[0]) if len(mode_values) == 1 else [float(v) for v in mode_values]
    )

    rows = [
        ("Count", int(len(clean))),
        ("Mean", float(clean.mean())),
        ("Median", float(clean.median())),
        ("Mode", mode_display),
        ("Minimum", float(clean.min())),
        ("Maximum", float(clean.max())),
        ("Range", float(clean.max() - clean.min())),
        ("Population variance", float(clean.var(ddof=0))),
        ("Sample variance", float(clean.var(ddof=1)) if len(clean) > 1 else np.nan),
        ("Population standard deviation", float(clean.std(ddof=0))),
        ("Sample standard deviation", float(clean.std(ddof=1)) if len(clean) > 1 else np.nan),
        ("First quartile (Q1)", q1),
        ("Second quartile (Q2)", q2),
        ("Third quartile (Q3)", q3),
        ("Interquartile range (IQR)", q3 - q1),
        ("Skewness", float(clean.skew()) if len(clean) > 2 else np.nan),
        ("Kurtosis (excess)", float(clean.kurtosis()) if len(clean) > 3 else np.nan),
    ]
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


def compute_rating_frequency(ratings: pd.Series) -> pd.DataFrame:
    """Build a frequency, percentage, and cumulative-share table per rating."""
    clean = pd.to_numeric(ratings, errors="coerce").dropna()
    if clean.empty:
        raise ValueError("Cannot compute rating frequency on an empty series.")

    counts = clean.value_counts().sort_index()
    pct = (counts.values / len(clean)) * 100.0
    table = pd.DataFrame(
        {
            "Rating": counts.index.astype(float),
            "Frequency": counts.values.astype(int),
            "Percentage": pct,
            "Cumulative_Percentage": np.cumsum(pct),
        }
    )
    return table.reset_index(drop=True)


def compute_basic_probabilities(
    ratings: pd.Series, confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
) -> pd.DataFrame:
    """Calculate empirical threshold probabilities with Wilson 95% CIs."""
    clean = pd.to_numeric(ratings, errors="coerce").dropna()
    n = len(clean)
    if n == 0:
        raise ValueError("Cannot compute probabilities on an empty series.")

    events = [
        ("Rating >= 4 stars", int((clean >= 4).sum())),
        ("Rating < 3 stars", int((clean < 3).sum())),
        ("Rating = 5 stars", int((clean == 5).sum())),
        ("Rating <= 3 stars", int((clean <= 3).sum())),
    ]
    rows = []
    for label, k in events:
        prob = k / n
        low, high = wilson_confidence_interval(k, n, confidence_level)
        rows.append(
            {
                "Event": label,
                "Count": k,
                "Total": n,
                "Probability": prob,
                "Percentage": prob * 100.0,
                "CI_Lower": float(low),
                "CI_Upper": float(high),
            }
        )
    return pd.DataFrame(rows)


def compute_city_probabilities(
    restaurants: pd.DataFrame,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> pd.DataFrame:
    """Compute conditional probability P(rating >= 4 | city[, state]) with Wilson CIs.

    Disambiguates identical city names across states when ``state`` is available.
    """
    city_data = restaurants.dropna(subset=["city", "stars"]).copy()
    city_data["high_rating"] = (city_data["stars"] >= 4).astype(int)

    has_state = "state" in city_data.columns and city_data["state"].notna().any()
    if has_state:
        city_data["state_clean"] = city_data["state"].fillna("UNKNOWN")
        group_cols = ["city", "state_clean"]
    else:
        group_cols = ["city"]

    summary = (
        city_data.groupby(group_cols, as_index=False)
        .agg(
            total_restaurants=("stars", "size"),
            high_rated=("high_rating", "sum"),
            average_rating=("stars", "mean"),
        )
        .query("total_restaurants >= @min_group_size")
        .copy()
    )
    if has_state:
        summary = summary.rename(columns={"state_clean": "state"})
        summary["city_label"] = summary["city"] + ", " + summary["state"]
    else:
        summary["city_label"] = summary["city"]

    summary["probability_high"] = summary["high_rated"] / summary["total_restaurants"]
    summary["percentage_high"] = summary["probability_high"] * 100.0
    ci_low, ci_high = wilson_confidence_interval(
        summary["high_rated"], summary["total_restaurants"], confidence_level
    )
    summary["ci_lower"] = ci_low
    summary["ci_upper"] = ci_high
    summary["ci_lower_pct"] = ci_low * 100.0
    summary["ci_upper_pct"] = ci_high * 100.0

    summary = summary.sort_values(
        ["probability_high", "total_restaurants"], ascending=[False, False]
    ).reset_index(drop=True)
    return summary


def compute_binomial_analysis(
    n: int, k: int, success_prob: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate X ~ Binomial(n, p) PMF, exact/tail probabilities, mean, and SD."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    if not (0 <= k <= n):
        raise ValueError(f"k must be in [0, {n}], got {k}.")
    if not (0.0 <= success_prob <= 1.0):
        raise ValueError(f"success_prob must be in [0, 1], got {success_prob}.")

    prob_exact_k = float(binom.pmf(k, n, success_prob))
    prob_at_least_k = float(binom.sf(k - 1, n, success_prob)) if k > 0 else 1.0
    expected_value = float(n * success_prob)
    variance = float(n * success_prob * (1.0 - success_prob))

    result = pd.DataFrame(
        [
            {
                "Number of trials (n)": int(n),
                "Required successes (k)": int(k),
                "Success probability (p)": float(success_prob),
                "Expected value E[X]": expected_value,
                "Variance Var[X]": variance,
                "Std dev SD[X]": float(np.sqrt(variance)),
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
            "cumulative_probability": binom.cdf(x_values, n, success_prob),
        }
    )
    return result, pmf_table


def compute_confidence_interval(
    ratings: pd.Series, confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
) -> pd.DataFrame:
    """Calculate the two-sided Student's t confidence interval for mean star rating."""
    clean = pd.to_numeric(ratings, errors="coerce").dropna()
    n = len(clean)
    if n < 2:
        raise ValueError("Insufficient valid data (n < 2) to compute a confidence interval.")

    mean = float(clean.mean())
    se = float(stats.sem(clean))
    if not np.isfinite(se) or se == 0.0:
        lower, upper = mean, mean
    else:
        lower, upper = stats.t.interval(
            confidence=confidence_level, df=n - 1, loc=mean, scale=se
        )
    return pd.DataFrame(
        [
            {
                "Sample size": int(n),
                "Mean rating": mean,
                "Standard error": se,
                "Confidence level": float(confidence_level),
                "Lower bound": float(lower),
                "Upper bound": float(upper),
                "Margin of error": float((upper - lower) / 2.0),
            }
        ]
    )


def detect_review_count_outliers(
    restaurants: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Detect review-count outliers using Tukey's 1.5 * IQR rule.

    Reports both the raw algebraic lower fence and the effective non-negative
    bound (since review counts cannot be negative).
    """
    counts = pd.to_numeric(restaurants["review_count"], errors="coerce").dropna()
    if counts.empty:
        raise ValueError("No valid review counts available for outlier detection.")

    q1 = float(counts.quantile(0.25))
    q3 = float(counts.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    rc_numeric = pd.to_numeric(restaurants["review_count"], errors="coerce")
    outlier_mask = rc_numeric.notna() & (
        (rc_numeric < lower_bound) | (rc_numeric > upper_bound)
    )
    outliers_df = restaurants.loc[outlier_mask].copy()

    summary: dict[str, float | int] = {
        "q1": q1,
        "median": float(counts.median()),
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "effective_lower_bound": max(0.0, lower_bound),
        "upper_bound": upper_bound,
        "max_review_count": float(counts.max()),
        "outlier_count": int(len(outliers_df)),
        "total_valid": int(len(counts)),
        "outlier_percentage": float(len(outliers_df) / len(counts) * 100.0),
    }
    return outliers_df, summary


def compute_state_summary(
    restaurants: pd.DataFrame, min_group_size: int = DEFAULT_MIN_GROUP_SIZE
) -> pd.DataFrame | None:
    """Aggregate restaurant count, rating, review, and high-rated share by state."""
    if "state" not in restaurants.columns or restaurants["state"].isna().all():
        return None

    working = restaurants.dropna(subset=["state", "stars"]).copy()
    working["high_rated"] = (working["stars"] >= 4).astype(int)

    summary = (
        working.groupby("state", as_index=False)
        .agg(
            restaurant_count=("business_id", "count"),
            average_rating=("stars", "mean"),
            std_rating=("stars", "std"),
            median_rating=("stars", "median"),
            high_rated_count=("high_rated", "sum"),
            average_review_count=("review_count", "mean"),
            median_review_count=("review_count", "median"),
        )
        .query("restaurant_count >= @min_group_size")
        .copy()
    )
    if summary.empty:
        return None

    summary["high_rated_pct"] = (
        summary["high_rated_count"] / summary["restaurant_count"] * 100.0
    )
    return summary.sort_values("average_rating", ascending=False).reset_index(drop=True)


def compute_category_summary(
    restaurants: pd.DataFrame,
    top_n: int = DEFAULT_TOP_CATEGORIES,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> pd.DataFrame:
    """Summarize top non-generic restaurant categories using exact multi-label tokens."""
    records: list[tuple[str, float, float, int]] = []
    has_reviews = "review_count" in restaurants.columns

    for row in restaurants.itertuples(index=False):
        tokens = parse_category_tokens(getattr(row, "categories", None))
        stars = getattr(row, "stars", np.nan)
        if pd.isna(stars):
            continue
        rc = float(getattr(row, "review_count", np.nan)) if has_reviews else np.nan
        high = 1 if stars >= 4 else 0
        for tok in tokens:
            if tok.lower() in GENERIC_CATEGORY_TOKENS:
                continue
            records.append((tok, float(stars), rc, high))

    if not records:
        return pd.DataFrame(
            columns=[
                "category",
                "restaurant_count",
                "average_rating",
                "median_rating",
                "std_rating",
                "high_rated_pct",
                "median_review_count",
            ]
        )

    exploded = pd.DataFrame(
        records, columns=["category", "stars", "review_count", "high_rated"]
    )
    summary = (
        exploded.groupby("category", as_index=False)
        .agg(
            restaurant_count=("stars", "size"),
            average_rating=("stars", "mean"),
            median_rating=("stars", "median"),
            std_rating=("stars", "std"),
            high_rated_pct=("high_rated", lambda s: float(s.mean() * 100.0)),
            median_review_count=("review_count", "median"),
        )
        .query("restaurant_count >= @min_group_size")
        .sort_values("restaurant_count", ascending=False)
        .head(top_n)
        .sort_values("average_rating", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def compute_price_summary(restaurants: pd.DataFrame) -> pd.DataFrame | None:
    """Summarize restaurant ratings and review counts by parsed Yelp price tier (1–4)."""
    if "price_range" not in restaurants.columns or restaurants["price_range"].isna().all():
        return None

    working = restaurants.dropna(subset=["price_range", "stars"]).copy()
    working["price_range"] = working["price_range"].astype(int)
    working["high_rated"] = (working["stars"] >= 4).astype(int)

    summary = (
        working.groupby("price_range", as_index=False)
        .agg(
            restaurant_count=("business_id", "count"),
            average_rating=("stars", "mean"),
            median_rating=("stars", "median"),
            std_rating=("stars", "std"),
            high_rated_pct=("high_rated", lambda s: float(s.mean() * 100.0)),
            median_review_count=("review_count", "median"),
        )
        .sort_values("price_range")
        .reset_index(drop=True)
    )
    price_labels = {1: "$ (Budget)", 2: "$$ (Moderate)", 3: "$$$ (Upscale)", 4: "$$$$ (Fine)"}
    summary["price_label"] = summary["price_range"].map(price_labels)
    return summary


def compute_popularity_segments(restaurants: pd.DataFrame) -> pd.DataFrame | None:
    """Segment restaurants into review-count quartile tiers and summarize ratings."""
    working = restaurants.dropna(subset=["review_count", "stars"]).copy()
    if len(working) < 8 or working["review_count"].nunique() < 4:
        return None

    # Use rank-based qcut to gracefully handle tied review counts.
    ranks = working["review_count"].rank(method="first")
    working["popularity_tier"] = pd.qcut(
        ranks,
        q=4,
        labels=["Q1: Low", "Q2: Moderate", "Q3: High", "Q4: Very High"],
    )
    working["high_rated"] = (working["stars"] >= 4).astype(int)

    summary = (
        working.groupby("popularity_tier", observed=True, as_index=False)
        .agg(
            restaurant_count=("business_id", "count"),
            min_reviews=("review_count", "min"),
            max_reviews=("review_count", "max"),
            median_reviews=("review_count", "median"),
            average_rating=("stars", "mean"),
            median_rating=("stars", "median"),
            std_rating=("stars", "std"),
            high_rated_pct=("high_rated", lambda s: float(s.mean() * 100.0)),
        )
    )
    return summary


def compute_review_time_series(reviews: pd.DataFrame) -> pd.DataFrame | None:
    """Aggregate monthly review volume and mean rating when review dates are available."""
    if "date" not in reviews.columns:
        return None
    working = reviews.copy()
    working["date"] = pd.to_datetime(working["date"], errors="coerce")
    working = working.dropna(subset=["date"])
    if working.empty:
        return None

    working["month"] = working["date"].dt.to_period("M").dt.to_timestamp()
    agg_spec: dict[str, tuple[str, str]] = {"review_volume": ("date", "size")}
    if "stars" in working.columns:
        working["stars"] = pd.to_numeric(working["stars"], errors="coerce")
        agg_spec["average_rating"] = ("stars", "mean")
    return working.groupby("month", as_index=False).agg(**agg_spec).sort_values("month")
