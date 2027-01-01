"""Validated joins for optional multi-table Yelp datasets (reviews, users, tips, check-ins)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from yelp_analysis.data.validation import validate_schema
from yelp_analysis.utils.logging_utils import get_logger

logger = get_logger("data.integration")


@dataclass(frozen=True)
class JoinAudit:
    """Diagnostics capturing join cardinality, duplication, and match coverage."""

    name: str
    join_key: str
    left_rows_before: int
    right_rows_before: int
    left_missing_keys: int
    right_missing_keys: int
    right_duplicate_keys: int
    matched_left_rows: int
    unmatched_left_rows: int
    rows_after_join: int
    row_delta: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "join_name": self.name,
            "join_key": self.join_key,
            "left_rows_before": self.left_rows_before,
            "right_rows_before": self.right_rows_before,
            "left_missing_keys": self.left_missing_keys,
            "right_missing_keys": self.right_missing_keys,
            "right_duplicate_keys": self.right_duplicate_keys,
            "matched_left_rows": self.matched_left_rows,
            "unmatched_left_rows": self.unmatched_left_rows,
            "rows_after_join": self.rows_after_join,
            "row_delta": self.row_delta,
        }


def validated_left_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: str,
    name: str,
    validate: str = "one_to_one",
) -> tuple[pd.DataFrame, JoinAudit]:
    """Perform a left join while auditing key integrity, duplicates, and match counts."""
    validate_schema(left, [on], dataset_name=f"{name}.left")
    validate_schema(right, [on], dataset_name=f"{name}.right")

    left_missing = int(left[on].isna().sum())
    right_missing = int(right[on].isna().sum())
    right_dups = int(right.dropna(subset=[on]).duplicated(subset=[on]).sum())

    # Prevent NaN-to-NaN Cartesian joins by excluding null keys on the right.
    right_valid = right.dropna(subset=[on]).copy()
    if validate in {"one_to_one", "many_to_one"} and right_dups > 0:
        raise ValueError(
            f"Join '{name}' expects unique '{on}' keys on the right table, "
            f"but found {right_dups} duplicate key rows."
        )

    right_keys = set(right_valid[on])
    matched_left = int(left[on].isin(right_keys).sum())
    unmatched_left = int(len(left) - matched_left)

    merged = left.merge(right_valid, on=on, how="left", validate=validate)
    audit = JoinAudit(
        name=name,
        join_key=on,
        left_rows_before=int(len(left)),
        right_rows_before=int(len(right)),
        left_missing_keys=left_missing,
        right_missing_keys=right_missing,
        right_duplicate_keys=right_dups,
        matched_left_rows=matched_left,
        unmatched_left_rows=unmatched_left,
        rows_after_join=int(len(merged)),
        row_delta=int(len(merged) - len(left)),
    )
    logger.info(
        "Join '%s' on '%s': %s -> %s rows (matched=%s, unmatched=%s, delta=%d).",
        name,
        on,
        f"{audit.left_rows_before:,}",
        f"{audit.rows_after_join:,}",
        f"{audit.matched_left_rows:,}",
        f"{audit.unmatched_left_rows:,}",
        audit.row_delta,
    )
    return merged, audit


def aggregate_reviews_by_business(reviews: pd.DataFrame) -> pd.DataFrame:
    """Aggregate review-level records to one row per ``business_id`` for safe joining."""
    validate_schema(reviews, ["business_id"], dataset_name="reviews")
    working = reviews.dropna(subset=["business_id"]).copy()

    if "stars" in working.columns:
        working["stars"] = pd.to_numeric(working["stars"], errors="coerce")
    if "date" in working.columns:
        working["date"] = pd.to_datetime(working["date"], errors="coerce")

    agg_spec: dict[str, tuple[str, str]] = {"review_rows_joined": ("business_id", "count")}
    if "stars" in working.columns:
        agg_spec["review_mean_stars"] = ("stars", "mean")
        agg_spec["review_std_stars"] = ("stars", "std")
    if "useful" in working.columns:
        working["useful"] = pd.to_numeric(working["useful"], errors="coerce")
        agg_spec["review_useful_sum"] = ("useful", "sum")
    if "date" in working.columns:
        agg_spec["first_review_date"] = ("date", "min")
        agg_spec["last_review_date"] = ("date", "max")

    return working.groupby("business_id", as_index=False).agg(**agg_spec)


def aggregate_tips_by_business(tips: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tip records to one row per ``business_id``."""
    validate_schema(tips, ["business_id"], dataset_name="tips")
    working = tips.dropna(subset=["business_id"]).copy()
    agg_spec: dict[str, tuple[str, str]] = {"tip_count": ("business_id", "count")}
    if "compliment_count" in working.columns:
        working["compliment_count"] = pd.to_numeric(working["compliment_count"], errors="coerce")
        agg_spec["tip_compliments_sum"] = ("compliment_count", "sum")
    return working.groupby("business_id", as_index=False).agg(**agg_spec)


def aggregate_checkins_by_business(checkins: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Yelp check-in records (comma-separated timestamps) per ``business_id``."""
    validate_schema(checkins, ["business_id", "date"], dataset_name="checkins")
    working = checkins.dropna(subset=["business_id"]).copy()
    working["checkin_count"] = working["date"].map(
        lambda val: len([t for t in str(val).split(",") if t.strip()]) if pd.notna(val) else 0
    )
    return working.groupby("business_id", as_index=False).agg(
        total_checkins=("checkin_count", "sum")
    )


def integrate_business_tables(
    restaurants: pd.DataFrame,
    reviews: pd.DataFrame | None = None,
    tips: pd.DataFrame | None = None,
    checkins: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[JoinAudit]]:
    """Safely join optional aggregated reviews, tips, and check-ins onto restaurants."""
    merged = restaurants.copy()
    audits: list[JoinAudit] = []

    if reviews is not None:
        rev_agg = aggregate_reviews_by_business(reviews)
        merged, audit = validated_left_join(
            merged, rev_agg, on="business_id", name="restaurants_reviews", validate="one_to_one"
        )
        audits.append(audit)

    if tips is not None:
        tip_agg = aggregate_tips_by_business(tips)
        merged, audit = validated_left_join(
            merged, tip_agg, on="business_id", name="restaurants_tips", validate="one_to_one"
        )
        audits.append(audit)

    if checkins is not None:
        chk_agg = aggregate_checkins_by_business(checkins)
        merged, audit = validated_left_join(
            merged, chk_agg, on="business_id", name="restaurants_checkins", validate="one_to_one"
        )
        audits.append(audit)

    return merged, audits
