"""Hypothesis tests with effect sizes, confidence intervals, and FDR adjustment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from yelp_analysis.analysis.correlation import format_pvalue
from yelp_analysis.data.cleaning import BOOLEAN_ATTRIBUTE_MAP, parse_category_tokens
from yelp_analysis.utils.config import (
    DEFAULT_ALPHA,
    DEFAULT_MIN_GROUP_SIZE,
    DEFAULT_TOP_CATEGORIES,
    GENERIC_CATEGORY_TOKENS,
)


def apply_fdr_correction(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg false discovery rate (FDR) p-value adjustment."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p.copy()

    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.empty(m, dtype=float)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        val = (m / (i + 1)) * ranked[i]
        running_min = min(running_min, val)
        adjusted[i] = min(1.0, running_min)

    result = np.empty(m, dtype=float)
    result[order] = adjusted
    return result


def _welch_df(s1: float, n1: int, s2: float, n2: int) -> float:
    """Welch-Satterthwaite effective degrees of freedom."""
    v1 = (s1**2) / n1
    v2 = (s2**2) / n2
    denom = (v1**2) / (n1 - 1) + (v2**2) / (n2 - 1)
    if denom == 0.0:
        return float(n1 + n2 - 2)
    return float(((v1 + v2) ** 2) / denom)


def _cohens_d_pooled(g1: pd.Series, g2: pd.Series) -> tuple[float, float]:
    """Return sample-size-weighted pooled Cohen's d and bias-corrected Hedges' g."""
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return 0.0, 0.0
    var1 = float(g1.var(ddof=1))
    var2 = float(g2.var(ddof=1))
    pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
    if pooled_var <= 0.0:
        return 0.0, 0.0
    d = float((g1.mean() - g2.mean()) / np.sqrt(pooled_var))
    # Small-sample bias correction factor J.
    df = n1 + n2 - 2
    j = 1.0 - (3.0 / (4.0 * df - 1.0)) if df > 1 else 1.0
    return d, float(d * j)


def _interpret_cohens_d(d: float) -> str:
    ad = abs(d)
    if ad < 0.2:
        return "negligible"
    if ad < 0.5:
        return "small"
    if ad < 0.8:
        return "medium"
    return "large"


def _two_group_comparison(
    group_a: pd.Series,
    group_b: pd.Series,
    label_a: str,
    label_b: str,
    test_name: str,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, object]:
    """Run Welch's t-test and Mann-Whitney U test with CIs and effect sizes."""
    a = pd.to_numeric(group_a, errors="coerce").dropna()
    b = pd.to_numeric(group_b, errors="coerce").dropna()
    if len(a) < 2 or len(b) < 2:
        raise ValueError(f"Groups '{label_a}' and '{label_b}' must each have >= 2 records.")

    n1, n2 = len(a), len(b)
    m1, m2 = float(a.mean()), float(b.mean())
    s1, s2 = float(a.std(ddof=1)), float(b.std(ddof=1))
    diff = m1 - m2

    t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
    df_w = _welch_df(s1, n1, s2, n2)
    se_diff = float(np.sqrt((s1**2) / n1 + (s2**2) / n2))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_w))
    ci_low = diff - t_crit * se_diff
    ci_high = diff + t_crit * se_diff

    d_pooled, hedges_g = _cohens_d_pooled(a, b)
    d_unweighted = (
        float(diff / np.sqrt((s1**2 + s2**2) / 2.0)) if (s1**2 + s2**2) > 0 else 0.0
    )

    u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
    # Rank-biserial correlation: r = 1 - 2U / (n1 * n2) (positive => group_a > group_b)
    rank_biserial = float((2.0 * u_stat) / (n1 * n2) - 1.0)

    decision = "Reject H0" if t_p < alpha else "Fail to reject H0"
    mag = _interpret_cohens_d(d_pooled)
    direction = "higher" if diff > 0 else ("lower" if diff < 0 else "equal")
    interpretation = (
        f"{label_a} mean ({m1:.3f}) is {abs(diff):.3f} stars {direction} than "
        f"{label_b} ({m2:.3f}); {decision} at alpha={alpha} (p={format_pvalue(float(t_p))}), "
        f"with a {mag} effect size (Cohen's d={d_pooled:.4f})."
    )

    return {
        "Test": test_name,
        "H0": f"Mean rating ({label_a}) = Mean rating ({label_b})",
        "H1": f"Mean rating ({label_a}) != Mean rating ({label_b})",
        f"{label_a} n": int(n1),
        f"{label_b} n": int(n2),
        f"{label_a} mean": m1,
        f"{label_b} mean": m2,
        "Mean difference": float(diff),
        "CI_Lower": float(ci_low),
        "CI_Upper": float(ci_high),
        "Welch_df": df_w,
        "T-statistic": float(t_stat),
        "P-value": float(t_p),
        "P-value (formatted)": format_pvalue(float(t_p)),
        "Cohens d (pooled)": d_pooled,
        "Hedges g": hedges_g,
        "Cohens d (unweighted)": d_unweighted,
        "Mann-Whitney U": float(u_stat),
        "Mann-Whitney p": float(u_p),
        "Rank-biserial r": rank_biserial,
        "Effect magnitude": mag,
        "Alpha": float(alpha),
        "Decision": decision,
        "Interpretation": interpretation,
    }


def run_open_closed_ttest(
    restaurants: pd.DataFrame, alpha: float = DEFAULT_ALPHA
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Compare star ratings of open vs. closed restaurants (Welch's t + Mann-Whitney U)."""
    open_data = restaurants.dropna(subset=["is_open", "stars"]).copy()
    normalized = open_data["is_open"].astype(str).str.strip().str.lower()

    group_open = pd.to_numeric(
        open_data.loc[normalized.isin(["1", "1.0", "true", "yes", "open"]), "stars"],
        errors="coerce",
    ).dropna()
    group_closed = pd.to_numeric(
        open_data.loc[normalized.isin(["0", "0.0", "false", "no", "closed"]), "stars"],
        errors="coerce",
    ).dropna()

    row = _two_group_comparison(
        group_open,
        group_closed,
        label_a="Open",
        label_b="Closed",
        test_name="Open vs. Closed Restaurants",
        alpha=alpha,
    )
    return pd.DataFrame([row]), group_open, group_closed


def run_high_vs_low_review_test(
    restaurants: pd.DataFrame, alpha: float = DEFAULT_ALPHA
) -> pd.DataFrame | None:
    """Compare ratings of high-review (>= median) vs. low-review (< median) restaurants."""
    working = restaurants.dropna(subset=["review_count", "stars"]).copy()
    if len(working) < 10:
        return None
    median_rc = float(working["review_count"].median())
    high = working.loc[working["review_count"] >= median_rc, "stars"]
    low = working.loc[working["review_count"] < median_rc, "stars"]
    if len(high) < 2 or len(low) < 2:
        return None

    row = _two_group_comparison(
        high,
        low,
        label_a="High-review",
        label_b="Low-review",
        test_name=f"High (>= {median_rc:.0f}) vs. Low (< {median_rc:.0f}) Review Count",
        alpha=alpha,
    )
    row["Split median review count"] = median_rc
    return pd.DataFrame([row])


def run_group_variance_test(
    restaurants: pd.DataFrame,
    group_col: str,
    target_col: str = "stars",
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    alpha: float = DEFAULT_ALPHA,
) -> pd.DataFrame | None:
    """Run one-way ANOVA (eta-squared) and Kruskal-Wallis (epsilon-squared) tests."""
    if group_col not in restaurants.columns:
        return None
    working = restaurants.dropna(subset=[group_col, target_col]).copy()
    if working.empty:
        return None

    counts = working[group_col].value_counts()
    eligible = counts[counts >= min_group_size].index.tolist()
    if len(eligible) < 2:
        return None

    groups = [
        pd.to_numeric(working.loc[working[group_col] == g, target_col], errors="coerce")
        .dropna()
        .to_numpy()
        for g in eligible
    ]
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 2:
        return None

    n_total = sum(len(g) for g in groups)
    k = len(groups)
    grand_mean = float(np.concatenate(groups).mean())
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = sum(np.sum((g - grand_mean) ** 2) for g in groups)
    eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0

    f_stat, anova_p = stats.f_oneway(*groups)
    h_stat, kw_p = stats.kruskal(*groups)
    # Epsilon-squared effect size for Kruskal-Wallis.
    epsilon_sq = (
        float(max(0.0, (h_stat - k + 1) / (n_total - k))) if n_total > k else 0.0
    )

    decision = "Reject H0" if kw_p < alpha else "Fail to reject H0"
    return pd.DataFrame(
        [
            {
                "Grouping variable": group_col,
                "Target variable": target_col,
                "Groups tested": int(k),
                "Total observations": int(n_total),
                "H0": f"All {group_col} groups share the same {target_col} distribution",
                "H1": f"At least one {group_col} group differs in {target_col}",
                "ANOVA F-statistic": float(f_stat),
                "ANOVA p-value": float(anova_p),
                "ANOVA p (formatted)": format_pvalue(float(anova_p)),
                "Eta-squared": eta_sq,
                "Kruskal-Wallis H": float(h_stat),
                "Kruskal-Wallis p-value": float(kw_p),
                "Kruskal-Wallis p (formatted)": format_pvalue(float(kw_p)),
                "Epsilon-squared": epsilon_sq,
                "Alpha": float(alpha),
                "Decision (Kruskal-Wallis)": decision,
            }
        ]
    )


def run_attribute_comparisons(
    restaurants: pd.DataFrame,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    alpha: float = DEFAULT_ALPHA,
) -> pd.DataFrame | None:
    """Compare ratings for binary parsed Yelp attributes with BH FDR adjustment."""
    rows = []
    for col in BOOLEAN_ATTRIBUTE_MAP.values():
        if col not in restaurants.columns:
            continue
        subset = restaurants.dropna(subset=[col, "stars"])
        true_grp = pd.to_numeric(subset.loc[subset[col] == 1.0, "stars"], errors="coerce").dropna()
        false_grp = pd.to_numeric(subset.loc[subset[col] == 0.0, "stars"], errors="coerce").dropna()
        if len(true_grp) < min_group_size or len(false_grp) < min_group_size:
            continue

        u_stat, u_p = stats.mannwhitneyu(true_grp, false_grp, alternative="two-sided")
        d_pooled, _ = _cohens_d_pooled(true_grp, false_grp)
        rank_biserial = float((2.0 * u_stat) / (len(true_grp) * len(false_grp)) - 1.0)
        rows.append(
            {
                "attribute": col.replace("attr_", ""),
                "n_true": int(len(true_grp)),
                "n_false": int(len(false_grp)),
                "mean_true": float(true_grp.mean()),
                "mean_false": float(false_grp.mean()),
                "mean_diff": float(true_grp.mean() - false_grp.mean()),
                "cohens_d": d_pooled,
                "mann_whitney_u": float(u_stat),
                "p_value": float(u_p),
                "rank_biserial_r": rank_biserial,
            }
        )

    if not rows:
        return None

    result = pd.DataFrame(rows)
    result["p_adjusted_fdr"] = apply_fdr_correction(result["p_value"].to_numpy())
    result["significant_fdr"] = result["p_adjusted_fdr"] < alpha
    return result.sort_values("mean_diff", ascending=False).reset_index(drop=True)


def run_category_comparisons(
    restaurants: pd.DataFrame,
    top_n: int = DEFAULT_TOP_CATEGORIES,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    alpha: float = DEFAULT_ALPHA,
) -> pd.DataFrame | None:
    """Compare each top cuisine/category against all other restaurants with FDR control.

    Note: because Yelp businesses carry multiple categories, one-vs-rest tests are
    used rather than treating overlapping categories as strictly independent groups.
    """
    working = restaurants.dropna(subset=["categories", "stars"]).copy()
    if working.empty:
        return None

    token_lists = working["categories"].map(
        lambda v: {t for t in parse_category_tokens(v) if t.lower() not in GENERIC_CATEGORY_TOKENS}
    )
    freq: dict[str, int] = {}
    for toks in token_lists:
        for tok in toks:
            freq[tok] = freq.get(tok, 0) + 1

    candidates = [
        cat for cat, count in sorted(freq.items(), key=lambda kv: kv[1], reverse=True)
        if count >= min_group_size
    ][:top_n]
    if not candidates:
        return None

    rows = []
    for cat in candidates:
        in_mask = token_lists.map(lambda toks, c=cat: c in toks)
        in_grp = working.loc[in_mask, "stars"]
        out_grp = working.loc[~in_mask, "stars"]
        if len(in_grp) < min_group_size or len(out_grp) < min_group_size:
            continue

        u_stat, u_p = stats.mannwhitneyu(in_grp, out_grp, alternative="two-sided")
        d_pooled, _ = _cohens_d_pooled(in_grp, out_grp)
        rows.append(
            {
                "category": cat,
                "n_in_category": int(len(in_grp)),
                "n_rest": int(len(out_grp)),
                "mean_in_category": float(in_grp.mean()),
                "mean_rest": float(out_grp.mean()),
                "mean_diff": float(in_grp.mean() - out_grp.mean()),
                "cohens_d": d_pooled,
                "mann_whitney_u": float(u_stat),
                "p_value": float(u_p),
            }
        )

    if not rows:
        return None

    result = pd.DataFrame(rows)
    result["p_adjusted_fdr"] = apply_fdr_correction(result["p_value"].to_numpy())
    result["significant_fdr"] = result["p_adjusted_fdr"] < alpha
    return result.sort_values("mean_diff", ascending=False).reset_index(drop=True)
