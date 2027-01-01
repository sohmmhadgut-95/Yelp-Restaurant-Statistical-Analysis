"""Schema validation and data-quality reporting."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd


def validate_schema(
    df: pd.DataFrame,
    required_columns: Iterable[str],
    dataset_name: str = "dataset",
) -> None:
    """Verify all required columns exist in ``df``."""
    required = {col.strip().lower() for col in required_columns}
    present = set(df.columns)
    missing = sorted(required - present)
    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}. "
            f"Available columns: {df.columns.tolist()}"
        )


def _column_profile(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build per-column missingness, type, and cardinality metadata."""
    total = len(df)
    profiles: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        # Treat blank strings separately from nulls in text columns for visibility.
        blank_count = 0
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_null_str = series.dropna()
            if len(non_null_str) and non_null_str.map(lambda v: isinstance(v, str)).any():
                blank_count = int(
                    non_null_str.map(lambda v: isinstance(v, str) and v.strip() == "").sum()
                )
        try:
            unique_count = int(series.nunique(dropna=True))
        except TypeError:
            # Unhashable cells (e.g., dicts/lists loaded directly from JSON).
            unique_count = int(series.dropna().astype(str).nunique())

        profiles.append(
            {
                "column": str(col),
                "dtype": str(series.dtype),
                "non_null_count": int(total - missing_count),
                "missing_count": missing_count,
                "missing_pct": round((missing_count / total * 100.0) if total else 0.0, 3),
                "blank_string_count": blank_count,
                "unique_count": unique_count,
            }
        )
    return profiles


def build_data_quality_report(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    cleaning_log: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a comprehensive, truthful data-quality report comparing raw vs. cleaned data."""
    raw_dup_rows = int(raw_df.duplicated(subset=["business_id"]).sum()) if "business_id" in raw_df.columns else 0
    raw_missing_id = (
        int(
            raw_df["business_id"].isna().sum()
            + raw_df["business_id"].dropna().astype(str).str.strip().eq("").sum()
        )
        if "business_id" in raw_df.columns
        else 0
    )
    cleaned_dup_rows = (
        int(cleaned_df.duplicated(subset=["business_id"]).sum())
        if "business_id" in cleaned_df.columns
        else 0
    )

    return {
        "raw_summary": {
            "rows": int(len(raw_df)),
            "columns": int(len(raw_df.columns)),
            "missing_business_id": raw_missing_id,
            "duplicate_business_id_rows": raw_dup_rows,
        },
        "cleaned_summary": {
            "rows": int(len(cleaned_df)),
            "columns": int(len(cleaned_df.columns)),
            "duplicate_business_id_rows": cleaned_dup_rows,
            "retention_rate_pct": round(
                (len(cleaned_df) / len(raw_df) * 100.0) if len(raw_df) else 0.0, 3
            ),
        },
        "cleaning_operations": cleaning_log or {},
        "raw_columns": _column_profile(raw_df),
        "cleaned_columns": _column_profile(cleaned_df),
    }


def format_data_quality_markdown(report: dict[str, Any]) -> str:
    """Render a data-quality report dictionary as clean Markdown."""
    raw_s = report["raw_summary"]
    clean_s = report["cleaned_summary"]
    ops = report.get("cleaning_operations", {})

    lines = [
        "# Data Quality Report",
        "",
        "## Overview",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Raw records | {raw_s['rows']:,} |",
        f"| Raw columns | {raw_s['columns']} |",
        f"| Missing/blank `business_id` (raw) | {raw_s['missing_business_id']:,} |",
        f"| Duplicate `business_id` rows (raw) | {raw_s['duplicate_business_id_rows']:,} |",
        f"| Cleaned restaurant records | {clean_s['rows']:,} |",
        f"| Cleaned columns | {clean_s['columns']} |",
        f"| Retention rate | {clean_s['retention_rate_pct']:.2f}% |",
        "",
    ]

    if ops:
        lines.extend(
            [
                "## Cleaning Operations Log",
                "",
                "| Step / Counter | Count |",
                "| --- | ---: |",
            ]
        )
        for key, value in ops.items():
            label = key.replace("_", " ").capitalize()
            formatted = f"{value:,}" if isinstance(value, int) else str(value)
            lines.append(f"| {label} | {formatted} |")
        lines.append("")

    lines.extend(
        [
            "## Missing Values & Schema (Raw Dataset)",
            "",
            "| Column | Dtype | Non-Null | Missing | Missing % | Blank Strings | Unique |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for col in report["raw_columns"]:
        lines.append(
            f"| `{col['column']}` | `{col['dtype']}` | {col['non_null_count']:,} | "
            f"{col['missing_count']:,} | {col['missing_pct']:.2f}% | "
            f"{col['blank_string_count']:,} | {col['unique_count']:,} |"
        )
    lines.append("")

    lines.extend(
        [
            "## Missing Values & Schema (Cleaned Restaurant Dataset)",
            "",
            "| Column | Dtype | Non-Null | Missing | Missing % | Blank Strings | Unique |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for col in report["cleaned_columns"]:
        lines.append(
            f"| `{col['column']}` | `{col['dtype']}` | {col['non_null_count']:,} | "
            f"{col['missing_count']:,} | {col['missing_pct']:.2f}% | "
            f"{col['blank_string_count']:,} | {col['unique_count']:,} |"
        )
    lines.append("")

    return "\n".join(lines)
