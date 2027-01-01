# Yelp Restaurant Statistical Analysis

Reproducible statistical analysis and data-engineering pipeline for Yelp restaurant data. Built originally as a Probability & Statistics course project across **52,268 restaurants** (filtered from 64,629 business records), then audited and refactored into a modular Python package (`src/yelp_analysis/`) with multi-format ingestion, strict data validation, enhanced statistical inference, multiple-comparison control, associational regression modeling, and publication-ready visualizations.

> **Data truthfulness note:** The raw dataset (`restaurants.csv`, ~61 MB) is excluded from Git via `.gitignore` and is not stored in this repository. The committed figures and tables under [`results/`](results/) are the preserved, authentic v1 baseline outputs from the real 52,268-restaurant Yelp run. See [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) for every bug found and fixed in v2.0.

---

## Key Baseline Findings (`results/`, n = 52,268)

| Analysis | Baseline Result |
| --- | --- |
| **Filtered dataset** | 52,268 unique restaurants (from 64,629 businesses) |
| **Star rating summary** | Mean = **3.5152**, Median = **3.50**, Mode = **4.0**, SD = **0.8296** |
| **Rating shape** | Skewness = **−0.5928** (moderately left-skewed), Excess Kurtosis = **−0.1125** |
| **95% Confidence Interval (mean)** | **[3.5081, 3.5223]** (`SE = 0.0036`) |
| **High-rated probability** | `P(Rating ≥ 4) = 44.67%` \| `P(Rating = 5) = 2.97%` \| `P(Rating < 3) = 18.15%` |
| **Binomial model (`n = 10`, `k = 7`)** | `P(X = 7) = 0.0721` (7.21%), `P(X ≥ 7) = 0.0982` (9.82%) |
| **Top city (`n ≥ 30`)** | **Gulfport** — **69.1%** high-rated (38 / 55 restaurants) |
| **Top state (`n ≥ 30`)** | **CA** — **3.76** average rating (1,161 restaurants) |
| **Ratings vs. review counts** | Pearson `r = 0.1551` (`p = 6.66e-279`), Spearman `ρ = 0.2040` (`p < 1e-300`) |
| **Review-count outliers (IQR)** | **5,341 restaurants** (10.22%) above upper fence of **203 reviews** (`Q1 = 13`, `Q3 = 89`) |
| **Open vs. closed (Welch's t-test)** | Open mean **3.5239** (`n = 34,987`) vs. Closed mean **3.4975** (`n = 17,281`); `t = 3.5733`, `p = 0.000353`, v1 unweighted Cohen's `d = 0.0325` |

> **Practical takeaway:** Although open restaurants have a statistically significant higher average rating than closed ones (`p = 0.000353`), the actual difference is only **0.026 stars**—a negligible effect size illustrating statistical significance vs. practical significance at large sample sizes.

---

## What Was Upgraded in v2.0

- **Modular architecture:** Refactored monolithic `analyze_restaurants.py` into `src/yelp_analysis/` (`utils`, `data`, `analysis`, `visualization`, `pipeline`, `cli`) with a backward-compatible `analyze_restaurants.py` wrapper.
- **Robust ingestion & validation:** Supports **CSV, TSV, JSON, JSONL/NDJSON, Excel, and Parquet**, optional chunked streaming, malformed-line handling, schema checks, and JSON/Markdown data-quality reports.
- **Cleaner Yelp data preparation:**
  - Exact multi-label token filtering for `"Restaurants"` (eliminates substring false positives).
  - Drops missing/blank `business_id` rows *before* deduplicating.
  - Float-safe `is_open` normalization (`1.0`/`0.0`/booleans/strings) preserving unknowns as `pd.NA`.
  - Nullifies negative/infinite `review_count` and invalid/`(0, 0)` coordinates instead of coercing to `0`.
  - Parses nested `attributes` (`price_range`, 10 binary attributes, alcohol/Wi-Fi/noise/attire) and `hours` (`hours_days_listed`) while distinguishing missing from `False`.
- **Optional multi-table integration:** Validated left joins for `reviews`, `tips`, and `checkins` with join cardinality, duplicate-key, unmatched-row, and before/after row-count audits.
- **Enhanced statistics & inference:**
  - **Wilson 95% score CIs** for empirical and city-level probabilities (plus `(city, state)` disambiguation).
  - **Weighted pooled Cohen's *d***, **Hedges' *g***, Welch–Satterthwaite df, 95% CI for mean difference, and **Mann–Whitney *U*** with rank-biserial *r*.
  - Underflow-safe p-value formatting (`< 1e-300` instead of `0.0`), Fisher-*z* CI for Pearson *r*, `log1p(review_count)`, and multi-variable Spearman correlation heatmap.
  - One-way **ANOVA (η²)** & **Kruskal–Wallis (ε²)** for states and price ranges; **Benjamini–Hochberg FDR**-adjusted tests for attributes and top categories.
  - Leak-free associational regression modeling (Baseline, Ridge, Decision Tree, Random Forest) with 5-fold cross-validation, deterministic seed, MAE/RMSE/R²/Adjusted R², residual diagnostics, and feature importances.
- **Upgraded visualizations:** Fixed the v1 `symlog` negative-axis bug on review-count charts, added Wilson CI error bars, jitter + binned mean trendline, overall-mean reference lines, group-mean diamonds with test annotations, and 9 new plots (category bar/box, price range, attribute effects, correlation heatmap, geographic map, popularity quartiles, regression diagnostics, feature importance).
- **Packaging & reproducibility:** `pyproject.toml`, structured logging, deterministic `--seed`, and a clean `src/` layout.

---

## Baseline Visualizations (`results/figures/`)

| Rating Distribution | Top Cities by `P(Rating ≥ 4)` |
| :---: | :---: |
| ![Distribution of Yelp Restaurant Ratings](results/figures/rating_histogram.png) | ![Top 10 Cities](results/figures/city_probability_chart.png) |

| Binomial Distribution (`n = 10`) | Average Rating by State |
| :---: | :---: |
| ![Binomial Distribution](results/figures/binomial_distribution.png) | ![State Ratings](results/figures/state_rating_chart.png) |

> *Note:* The preserved v1 baseline charts `results/figures/rating_review_correlation.png` and `results/figures/review_count_boxplot.png` show an empty negative axis caused by an unclipped `symlog` scale. That bug is fixed in `src/yelp_analysis/visualization/plots.py` and will regenerate cleanly once `restaurants.csv` is supplied.

---

## Project Structure

```text
Yelp-Restaurant-Statistical-Analysis/
├── src/yelp_analysis/
│   ├── utils/
│   │   ├── config.py             # Central AnalysisConfig, defaults, palette
│   │   └── logging_utils.py      # Structured logging setup
│   ├── data/
│   │   ├── ingestion.py          # CSV/TSV/JSON/JSONL/Excel/Parquet loaders
│   │   ├── validation.py         # Schema checks & data-quality reporting
│   │   ├── cleaning.py           # Exact category filter & attribute parsing
│   │   └── integration.py        # Validated joins for reviews/tips/check-ins
│   ├── analysis/
│   │   ├── descriptive.py        # EDA, Wilson CIs, binomial, category/price/tiers
│   │   ├── correlation.py        # Pearson/Spearman + Fisher-z CI + matrix
│   │   ├── hypothesis_testing.py # Welch t, MWU, ANOVA/KW, BH FDR corrections
│   │   └── regression.py         # Leak-free associational regression modeling
│   ├── visualization/
│   │   └── plots.py              # Publication-ready matplotlib/seaborn figures
│   ├── pipeline.py               # End-to-end orchestration & report writing
│   ├── cli.py                    # Argument parsing & CLI entrypoint
│   └── __main__.py               # python -m yelp_analysis support
├── docs/
│   ├── AUDIT_REPORT.md           # Full v1 audit findings & fixes
│   └── METHODOLOGY.md            # Formulas, assumptions & limitations
├── data/                         # Local raw/processed/sample datasets (gitignored)
├── outputs/                      # Reproducible v2 tables, figures & reports
├── results/                      # Preserved authentic v1 baseline (52,268 rows)
├── analyze_restaurants.py        # Backward-compatible CLI shim & notebook re-exports
├── PAS_CP.ipynb                  # Interactive Jupyter notebook
├── pyproject.toml                # Package & ruff configuration
└── requirements.txt              # Dependency manifest
```

---

## Getting Started

### Install & Run with `uv`

```bash
uv run --with pandas --with numpy --with matplotlib --with seaborn --with scipy --with scikit-learn \
  python3 analyze_restaurants.py --input data/raw/restaurants.csv --output-dir outputs
```

### Install & Run with `pip` / `venv`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

# Either entrypoint works:
yelp-analysis --input data/raw/restaurants.csv --output-dir outputs
# or:
python3 analyze_restaurants.py --input data/raw/restaurants.csv --output-dir outputs
```

### Optional Multi-Table & Reproducibility Flags

```bash
python3 analyze_restaurants.py \
  --input data/raw/yelp_academic_dataset_business.json \
  --reviews data/raw/yelp_academic_dataset_review.json \
  --tips data/raw/yelp_academic_dataset_tip.json \
  --checkins data/raw/yelp_academic_dataset_checkin.json \
  --output-dir outputs \
  --chunk-size 50000 \
  --min-group-size 30 \
  --alpha 0.05 \
  --seed 42
```

Run `python3 analyze_restaurants.py --help` to see all options (`--no-plots`, `--no-regression`, `--no-processed-data`, `--binom-n`, `--binom-k`, `--top-categories`, `--log-level`).

### Run the Jupyter Notebook

```bash
jupyter notebook PAS_CP.ipynb
```

---

## Documentation

- [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) — detailed audit findings, baseline verification, and v2.0 repairs.
- [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) — statistical formulas, assumptions, multiple-comparison control, and interpretive caveats.
