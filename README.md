# Yelp Restaurant Statistical Analysis

Probability and statistical analysis of Yelp restaurant ratings and review counts across **52,268 restaurants** (filtered from 64,629 business records). Built as a Probability & Statistics course project and refactored into a clean, reproducible Python CLI pipeline and Jupyter notebook.

## Key Findings

| Analysis | Result |
| --- | --- |
| **Filtered dataset** | 52,268 unique restaurants (from 64,629 businesses) |
| **Star rating summary** | Mean = **3.5152**, Median = **3.50**, Mode = **4.0**, SD = **0.8296** |
| **Rating shape** | Skewness = **−0.5928** (moderately left-skewed), Excess Kurtosis = **−0.1125** |
| **95% Confidence Interval (mean)** | **[3.5081, 3.5223]** (`SE = 0.0036`) |
| **High-rated probability** | `P(Rating ≥ 4) = 44.67%` \| `P(Rating = 5) = 2.97%` \| `P(Rating < 3) = 18.15%` |
| **Binomial model (`n = 10`, `k = 7`)** | `P(X = 7) = 0.0721` (7.21%), `P(X ≥ 7) = 0.0982` (9.82%) |
| **Top city (`n ≥ 30`)** | **Gulfport** — **69.1%** high-rated (38 / 55 restaurants) |
| **Top state (`n ≥ 30`)** | **CA** — **3.76** average rating (1,161 restaurants) |
| **Ratings vs. review counts** | Pearson `r = 0.1551` (`p = 6.66e-279`), Spearman `ρ = 0.2040` (`p ≈ 0`) |
| **Review-count outliers (IQR)** | **5,341 restaurants** (10.22%) above upper fence of **203 reviews** (`Q1 = 13`, `Q3 = 89`) |
| **Open vs. closed (Welch's t-test)** | Open mean **3.5239** (`n = 34,987`) vs. Closed mean **3.4975** (`n = 17,281`); `t = 3.5733`, `p = 0.000353`, **Cohen's `d = 0.0325`** |

> **Practical takeaway:** Although open restaurants have a statistically significant higher average rating than closed ones (`p = 0.000353`), the actual difference is only **0.026 stars** (`d = 0.0325`, a negligible effect size)—a classic illustration of statistical significance vs. practical significance at large sample sizes.

## Visualizations

| Rating Distribution | Top Cities by `P(Rating ≥ 4)` |
| :---: | :---: |
| ![Distribution of Yelp Restaurant Ratings](results/figures/rating_histogram.png) | ![Top 10 Cities](results/figures/city_probability_chart.png) |

| Binomial Distribution (`n = 10`) | Average Rating by State |
| :---: | :---: |
| ![Binomial Distribution](results/figures/binomial_distribution.png) | ![State Ratings](results/figures/state_rating_chart.png) |

| Ratings vs. Review Counts | Open vs. Closed Restaurants |
| :---: | :---: |
| ![Ratings vs Review Counts](results/figures/rating_review_correlation.png) | ![Open vs Closed Comparison](results/figures/open_closed_comparison.png) |

Additional plots in [`results/figures/`](results/figures/):
- [`rating_frequency_chart.png`](results/figures/rating_frequency_chart.png) — percentage share per 0.5-star rating
- [`rating_boxplot.png`](results/figures/rating_boxplot.png) — star rating spread and quartiles
- [`review_count_boxplot.png`](results/figures/review_count_boxplot.png) — log-scaled review-count outlier distribution

## Repository Structure

```text
yelp-restaurant-statistical-analysis/
├── analyze_restaurants.py      # Modular CLI pipeline for the full analysis
├── PAS_CP.ipynb                # Interactive Jupyter notebook (with saved outputs)
├── requirements.txt            # Python dependencies
├── .gitignore                  # Excludes raw/large datasets and temp files
├── README.md
└── results/
    ├── tables/                 # Summary CSV outputs committed to this repo
    │   ├── basic_probabilities.csv
    │   ├── binomial_results.csv
    │   ├── city_probability.csv
    │   ├── confidence_interval.csv
    │   ├── correlation_results.csv
    │   ├── descriptive_statistics.csv
    │   ├── hypothesis_test_results.csv
    │   ├── rating_frequency.csv
    │   └── state_summary.csv
    └── figures/                # Generated publication-ready PNG charts
        ├── binomial_distribution.png
        ├── city_probability_chart.png
        ├── open_closed_comparison.png
        ├── rating_boxplot.png
        ├── rating_frequency_chart.png
        ├── rating_histogram.png
        ├── rating_review_correlation.png
        ├── review_count_boxplot.png
        └── state_rating_chart.png
```

## Dataset

The raw dataset (`restaurants.csv`, ~61 MB) and large derived CSVs (`cleaned_yelp_restaurants.csv`, ~51 MB; `review_count_outliers.csv`, ~7 MB) are excluded from Git via `.gitignore` to keep the repository lightweight.

To reproduce the analysis from scratch:
1. Place the Yelp restaurant CSV (e.g., from the [Yelp Open Dataset](https://www.yelp.com/dataset) business subset) at `./restaurants.csv` (or pass `--input <path>`).
2. Required columns: `business_id`, `stars`, `review_count`, `categories`, `city`, `is_open` (`state` is optional and enables state-level summaries).

## Getting Started

### Option 1: Run with Python / `venv`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 analyze_restaurants.py
```

### Option 2: Run with `uv` (no manual virtualenv needed)

```bash
uv run --with pandas --with numpy --with matplotlib --with seaborn --with scipy \
  python3 analyze_restaurants.py
```

### CLI Options

```bash
python3 analyze_restaurants.py --help
```

| Flag | Default | Description |
| --- | --- | --- |
| `--input` | `restaurants.csv` | Path to the raw Yelp businesses CSV |
| `--output-dir` | `results` | Output directory for tables, figures, and derived CSVs |
| `--min-group-size` | `30` | Minimum restaurants required to include a city or state |
| `--binom-n` | `10` | Number of trials `n` in the binomial model |
| `--binom-k` | `7` | Target successes `k` for `P(X = k)` and `P(X ≥ k)` |
| `--alpha` | `0.05` | Significance level for Welch's t-test |
| `--no-plots` | `false` | Export summary tables only (skip chart rendering) |

### Run the Jupyter Notebook

```bash
jupyter notebook PAS_CP.ipynb
```

## Statistical Methodology

1. **Data Cleaning:** Deduplicates records by `business_id`, strips spurious `unnamed:*` export columns, validates schema, coerces `stars` and `review_count` to numeric, restricts ratings to `[1, 5]`, and filters businesses whose `categories` contain `"Restaurants"`.
2. **Descriptive Statistics & Distribution:** Computes central tendency, population & sample variance/SD, quartiles, IQR, skewness, and excess kurtosis alongside 0.5-star frequency bins matching Yelp's rating granularity.
3. **Empirical & Conditional Probabilities:** Estimates threshold probabilities (`≥ 4`, `< 3`, `= 5`, `≤ 3`) and per-city conditional probabilities `P(Rating ≥ 4 | City)` filtered to cities with at least 30 restaurants.
4. **Binomial Modeling:** Models the count of high-rated restaurants in a sample of `n` independent picks as $X \sim \text{Binomial}(n, p)$.
5. **Interval Estimation:** Computes the two-sided 95% Student's $t$ confidence interval for the population mean rating.
6. **Correlation Analysis:** Evaluates both linear (**Pearson `r`**) and monotonic (**Spearman `ρ`**) associations between star ratings and review counts.
7. **Outlier Detection:** Flags extreme review counts using Tukey's `1.5 × IQR` rule and saves the full outlier subset locally.
8. **Hypothesis Testing:** Compares open vs. closed restaurant ratings using Welch's two-sample t-test (no equal-variance assumption) and reports **Cohen's `d`** for practical effect size.

## License

This project is shared for educational and portfolio purposes.
