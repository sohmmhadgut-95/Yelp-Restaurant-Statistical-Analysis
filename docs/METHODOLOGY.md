# Statistical Methodology & Limitations

This document summarizes the statistical methods, formulas, assumptions, and interpretive caveats used by `yelp_analysis`.

---

## 1. Data Hygiene & Missingness Semantics

- **Missing vs. Zero vs. False vs. Unknown:** Missing values (`NaN` / `None` / `"None"`) are never silently replaced with `0` or `False`. Invalid `review_count` (< 0 or non-finite) and invalid geographic coordinates (out of range or `(0, 0)`) are converted to `NaN` and counted in the data-quality report.
- **Exact restaurant classification:** Yelp's `categories` field is a comma-delimited multi-label string. Filtering checks exact case-insensitive membership of the token `"restaurants"`.
- **Nested attributes:** Parsed safely via `ast.literal_eval` (with JSON fallback) to recover `RestaurantsPriceRange2`, ten binary attributes, four categorical attributes, and listed operating days (`hours_days_listed`).

---

## 2. Descriptive Statistics, Probability, & Intervals

- **Rating distribution:** Mean, median, mode, min/max/range, population (`ddof=0`) and sample (`ddof=1`) variance/SD, quartiles, IQR, skewness, and adjusted excess kurtosis.
- **Wilson score confidence intervals:** Used for all empirical threshold probabilities and per-city conditional probabilities $P(\text{Rating} \ge 4 \mid \text{City, State})$ because Wilson intervals behave reliably near boundaries and for smaller cities ($n \approx 30$).
- **Binomial model:** $X \sim \text{Binomial}(n, p)$ with $p = P(\text{Rating} \ge 4)$, reporting $E[X] = np$, $\text{Var}[X] = np(1-p)$, $P(X = k)$, and $P(X \ge k)$.
  - *Caveat:* Assumes independent, identically distributed draws; real-world sampling within a single city or brand violates strict independence.
- **Mean rating CI:** Two-sided Student's $t$ confidence interval $\bar{x} \pm t_{\alpha/2, n-1} \cdot \text{SE}$.
- **Outlier detection:** Tukey's $1.5 \times \text{IQR}$ rule reports both the algebraic lower fence $Q_1 - 1.5\cdot\text{IQR}$ and the non-negative effective lower bound $\max(0, Q_1 - 1.5\cdot\text{IQR})$.

---

## 3. Correlation Analysis

- **Pearson $r$:** Measures linear association; paired with asymptotic Fisher-$z$ 95% confidence intervals. Sensitive to extreme skew and outliers (hence also computed on `log1p(review_count)`).
- **Spearman $\rho$:** Measures monotonic rank association; invariant to monotonic transforms and robust to extreme review counts.
- **Underflow handling:** Very small p-values below machine precision display as `< 1e-300` rather than `0.0`.
- **Interpretation:** Correlation measures association only and does not imply causation.

---

## 4. Hypothesis Testing & Multiple Comparisons

- **Two-group tests (Open vs. Closed; High- vs. Low-review):**
  - Parametric: Two-sided **Welch's *t*-test** (does not assume equal variances), Welch–Satterthwaite degrees of freedom, 95% CI for mean difference, sample-size-weighted pooled **Cohen's *d***, bias-corrected **Hedges' *g***, and unweighted *d* (for backward comparison).
  - Non-parametric robustness check: Two-sided **Mann–Whitney *U* test** with rank-biserial correlation $r = \frac{2U}{n_1 n_2} - 1$.
  - Large sample sizes easily yield tiny p-values for trivial differences; always interpret p-values alongside effect sizes and confidence intervals.
- **Multi-group tests (`state`, `price_range`):** One-way **ANOVA** with $\eta^2 = SS_{\text{between}} / SS_{\text{total}}$ and non-parametric **Kruskal–Wallis** with $\epsilon^2 = \max\!\left(0, \frac{H - k + 1}{n - k}\right)$.
- **Attribute & category tests:** Mann–Whitney *U* tests with **Benjamini–Hochberg FDR** adjustment ($q < \alpha$) to control the false discovery rate across multiple simultaneous tests. Overlapping restaurant categories are tested one-vs-rest rather than as strictly disjoint groups.

---

## 5. Associational Regression Modeling

- **Target:** `stars` (user-generated Yelp average rating).
- **Predictors (leak-free metadata only):** `log_review_count`, `is_open`, `price_range`, `category_count`, `hours_days_listed`, parsed boolean attributes, grouped `state` (one-hot), and top non-generic category indicators.
- **Evaluation:** Fixed random seed (`--seed 42`), 80/20 train/test split, 5-fold cross-validation inside `scikit-learn` `Pipeline` + `ColumnTransformer` (imputation and scaling fit strictly within folds). Compares Baseline (Mean), Ridge Regression, Decision Tree, and Random Forest using MAE, RMSE, $R^2$, and Adjusted $R^2$.
- **Crucial Limitation:** Yelp star ratings are noisy, user-generated perceptions shaped by reviewer self-selection, platform age, cuisine expectations, and geographic demographics. These models quantify statistical *associations* in metadata and **cannot** measure objective restaurant quality.
