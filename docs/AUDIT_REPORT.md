# Repository Audit Report

**Repository:** `sohmmhadgut-95/Yelp-Restaurant-Statistical-Analysis`  
**Audit Date:** 2027-01-01  
**Baseline Commit:** `c473074` (`Initial commit: refined Yelp restaurant statistical analysis`)

---

## 1. Original Repository Overview

- **Tech stack:** Python 3.x (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `jupyter`).
- **Original files:** `analyze_restaurants.py` (817 lines, monolithic CLI script), `PAS_CP.ipynb` (26 cells with saved outputs), `requirements.txt`, `.gitignore`, `README.md`, and committed v1 baseline outputs under `results/tables/` (9 CSVs) and `results/figures/` (9 PNGs).
- **Raw dataset status:** `restaurants.csv` (~61 MB, 64,629 businesses / 52,268 restaurants) is excluded via `.gitignore` and is **not** present locally. All authentic v1 baseline outputs in `results/` were therefore **preserved untouched** rather than replaced with fabricated or synthetic numbers.
- **Math verification of committed baseline tables:** Independently recomputed mean, variance, SD, skewness, adjusted excess kurtosis, SE, empirical probabilities, binomial PMF/SF, and weighted group-mean check from `results/tables/rating_frequency.csv` and `results/tables/hypothesis_test_results.csv`. All baseline numbers are internally consistent and accurately derived from the 52,268-restaurant dataset.

---

## 2. Issues Identified & Repairs Implemented

| Area | Issue Found in Baseline | Fix Implemented in v2.0 |
| --- | --- | --- |
| **Category filtering** | `str.contains("Restaurants", case=False)` matched substrings (e.g., `"Restaurants Supplies"`). | `parse_category_tokens()` + `is_restaurant_category()` split comma/semicolon tokens and enforce exact token equality (`"restaurants"`). |
| **Deduplication order** | `drop_duplicates(subset="business_id")` collapsed all missing `business_id` rows into one row. | Blank/null `business_id` rows are counted, logged, and dropped *before* deduplicating valid IDs. |
| **`is_open` parsing** | String matching checked `["1", "true"]` / `["0", "false"]`, missing float strings `"1.0"` / `"0.0"` when NaNs trigger float coercion. | `normalize_is_open()` handles ints, floats, booleans, and string forms while preserving missing/unknown as nullable `Int64` (`pd.NA`). |
| **Numeric & geo validation** | Negative/infinite `review_count` values and invalid/zero-island `(latitude, longitude)` coordinates were not checked. | Negative/non-finite review counts and out-of-range or `(0, 0)` coordinates are explicitly nullified (`NaN`) and logged—never coerced to `0`. |
| **Nested Yelp attributes** | `attributes` (price range, delivery, takeout, outdoor seating, etc.) and `hours` were ignored. | Safe `ast.literal_eval`/`json.loads` parser extracts `price_range`, 10 binary attributes, 4 categorical attributes, and `hours_days_listed`, distinguishing missing/`None` from `False`. |
| **City grouping** | `groupby("city")` merged identically named cities across different states, and small `n` cities ranked near the top with no uncertainty shown. | Groups by `(city, state)` when `state` is available and computes **95% Wilson score confidence intervals** alongside percentages. |
| **Cohen's *d* formula** | Computed unweighted average variance `(s₁² + s₂²)/2` despite unbalanced groups (`n_open = 34,987` vs. `n_closed = 17,281`). | Reports sample-size-weighted pooled Cohen's *d*, bias-corrected Hedges' *g*, unweighted *d* (for comparison with v1), Welch–Satterthwaite df, 95% CI for mean difference, and non-parametric Mann–Whitney *U* with rank-biserial *r*. |
| **P-value underflow** | Spearman p-value displayed as literal `0.0` in `correlation_results.csv`. | `format_pvalue()` formats zero/underflowed values cleanly as `< 1e-300`. |
| **Correlation scope** | Only linear/rank correlation between `stars` and raw `review_count` (no CI, no log transform, no matrix). | Adds `log1p(review_count)`, Fisher-*z* 95% CI for Pearson *r*, and multi-variable Spearman correlation matrix/heatmap. |
| **Plot bug (`symlog`)** | `rating_review_correlation.png` and `review_count_boxplot.png` called `set_xscale("symlog")` without `xlim`, producing an empty negative half (`-10²` to `0`). | `_apply_positive_log_x()` uses true `log` scale for positive counts (or `symlog` anchored at `left=0` if zeros exist) with readable integer ticks. |
| **Visualization readability** | Overplotted correlation dots hid weak trend; open/closed boxplot hid identical medians; state/city charts lacked reference lines and CIs. | Added jitter + binned mean trendline, group-mean diamonds & test stats on open/closed plot, Wilson CI error bars on cities, overall-mean reference lines, and 9 new charts. |
| **Multi-format ingestion** | CSV only; no chunked streaming, no multi-table join validation, no data-quality report. | Added CSV/TSV/JSON/JSONL/Excel/Parquet loaders with chunking, malformed-JSON skipping, validated multi-table joins (`reviews`, `tips`, `checkins`), and JSON/Markdown data-quality reports. |
| **Code organization** | Single 817-line script, bare `print()` calls, no packaging, no deterministic seeds. | Refactored into `src/yelp_analysis/`, added `pyproject.toml`, structured logging, deterministic `--seed`, and backward-compatible `analyze_restaurants.py` shim. |
| **Deeper analytics** | No cuisine, price, attribute, popularity-tier, geographic, multiple-comparison, or regression analysis. | Added exact multi-label category summaries, price & popularity-tier summaries, ANOVA/Kruskal–Wallis with η²/ε², BH FDR-adjusted attribute & category tests, and leak-free associational regression modeling. |

---

## 3. Preserved Baseline Artifacts (`results/`)

Because raw `restaurants.csv` is not present locally, the original committed outputs remain intact under `results/` as the authentic v1 reference run (52,268 restaurants):
- `results/tables/*.csv` (9 tables)
- `results/figures/*.png` (9 charts — note that `rating_review_correlation.png` and `review_count_boxplot.png` reflect the v1 `symlog` rendering bug and will be replaced automatically if you re-run with `--output-dir results` after supplying `restaurants.csv`).
