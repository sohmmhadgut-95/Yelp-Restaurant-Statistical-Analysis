"""Correlation analysis with confidence intervals and multi-variable matrix."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from yelp_analysis.utils.config import DEFAULT_CONFIDENCE_LEVEL


def _fisher_z_ci(
    r: float, n: int, confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
) -> tuple[float, float]:
    """Compute asymptotic Fisher z confidence interval for Pearson correlation."""
    if n <= 3 or abs(r) >= 1.0:
        return (float("nan"), float("nan"))
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    z_crit = float(stats.norm.ppf(1.0 - (1.0 - confidence_level) / 2.0))
    return (float(np.tanh(z - z_crit * se)), float(np.tanh(z + z_crit * se)))


def format_pvalue(p: float) -> str:
    """Format very small p-values safely without displaying misleading '0.0'."""
    if not np.isfinite(p):
        return "NaN"
    if p == 0.0 or p < 1e-300:
        return "< 1e-300"
    if p < 1e-4:
        return f"{p:.3e}"
    return f"{p:.6f}"


def compute_correlations(
    restaurants: pd.DataFrame,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Pearson and Spearman correlations between stars and review counts.

    Also computes correlations against ``log1p(review_count)`` when present to
    account for right skewness in review counts. Correlation does not imply causation.
    """
    corr_data = restaurants[["stars", "review_count"]].copy()
    corr_data["stars"] = pd.to_numeric(corr_data["stars"], errors="coerce")
    corr_data["review_count"] = pd.to_numeric(corr_data["review_count"], errors="coerce")
    corr_data = corr_data.dropna()

    if len(corr_data) < 3:
        raise ValueError("Not enough valid rows (need >= 3) to compute correlations.")

    rows = []
    pairs = [("stars", "review_count", "stars vs. review_count")]
    corr_data["log_review_count"] = np.log1p(corr_data["review_count"].clip(lower=0))
    pairs.append(("stars", "log_review_count", "stars vs. log1p(review_count)"))

    for x_col, y_col, label in pairs:
        x = corr_data[x_col]
        y = corr_data[y_col]
        n = int(len(corr_data))

        pearson_r, pearson_p = stats.pearsonr(x, y)
        ci_low, ci_high = _fisher_z_ci(float(pearson_r), n, confidence_level)
        rows.append(
            {
                "Pair": label,
                "Method": "Pearson",
                "Correlation coefficient": float(pearson_r),
                "CI_Lower": ci_low,
                "CI_Upper": ci_high,
                "P-value": float(pearson_p),
                "P-value (formatted)": format_pvalue(float(pearson_p)),
                "Records": n,
                "Note": "Measures linear association; sensitive to outliers/skew.",
            }
        )

        spearman_r, spearman_p = stats.spearmanr(x, y)
        rows.append(
            {
                "Pair": label,
                "Method": "Spearman",
                "Correlation coefficient": float(spearman_r),
                "CI_Lower": float("nan"),
                "CI_Upper": float("nan"),
                "P-value": float(spearman_p),
                "P-value (formatted)": format_pvalue(float(spearman_p)),
                "Records": n,
                "Note": "Measures monotonic rank association; robust to skew/outliers.",
            }
        )

    return pd.DataFrame(rows), corr_data


def compute_correlation_matrix(
    restaurants: pd.DataFrame, method: str = "spearman"
) -> pd.DataFrame:
    """Compute a pairwise correlation matrix across available numerical features."""
    candidate_cols = [
        "stars",
        "review_count",
        "log_review_count",
        "is_open",
        "price_range",
        "category_count",
        "hours_days_listed",
        "latitude",
        "longitude",
    ]
    available = []
    numeric_frame = pd.DataFrame(index=restaurants.index)
    for col in candidate_cols:
        if col in restaurants.columns:
            series = pd.to_numeric(restaurants[col], errors="coerce")
            if series.notna().sum() >= 3 and series.nunique(dropna=True) > 1:
                numeric_frame[col] = series
                available.append(col)

    if len(available) < 2:
        return pd.DataFrame()

    return numeric_frame[available].corr(method=method)
