"""Data cleaning, exact category parsing, and nested Yelp attribute extraction."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

import numpy as np
import pandas as pd

from yelp_analysis.utils.logging_utils import get_logger

logger = get_logger("data.cleaning")

# Maps nested Yelp attribute keys to clean snake_case feature column names.
BOOLEAN_ATTRIBUTE_MAP: dict[str, str] = {
    "RestaurantsDelivery": "attr_delivery",
    "RestaurantsTakeOut": "attr_takeout",
    "OutdoorSeating": "attr_outdoor_seating",
    "RestaurantsReservations": "attr_reservations",
    "BusinessAcceptsCreditCards": "attr_credit_cards",
    "RestaurantsGoodForGroups": "attr_good_for_groups",
    "GoodForKids": "attr_good_for_kids",
    "HasTV": "attr_has_tv",
    "Caters": "attr_caters",
    "BikeParking": "attr_bike_parking",
}

_UNKNOWN_SENTINELS = frozenset({"", "none", "null", "nan", "unknown", "u'none'", "'none'"})


def parse_category_tokens(value: Any) -> list[str]:
    """Split a Yelp categories field into cleaned, unique category tokens.

    Handles comma- and semicolon-delimited strings as well as pre-parsed lists.
    Returns an empty list for missing values rather than fabricating a label.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, set)):
        raw_tokens = [str(item) for item in value]
    else:
        text = str(value).strip()
        if not text:
            return []
        raw_tokens = re.split(r"[,;|]", text)

    seen: set[str] = set()
    tokens: list[str] = []
    for token in raw_tokens:
        cleaned = re.sub(r"\s+", " ", token.strip())
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            tokens.append(cleaned)
    return tokens


def is_restaurant_category(value: Any) -> bool:
    """Return True only if ``restaurants`` is an exact category token.

    Avoids false positives from naive substring checks (e.g., 'Restaurants Supplies').
    """
    return any(tok.lower() == "restaurants" for tok in parse_category_tokens(value))


def normalize_is_open(series: pd.Series) -> pd.Series:
    """Normalize Yelp ``is_open`` flags into nullable integer (1, 0, or pd.NA).

    Handles booleans, ints, floats (e.g., ``1.0`` / ``0.0``), and string representations
    without silently turning missing or unknown values into ``0``.
    """
    result = pd.Series(pd.NA, index=series.index, dtype="Int64")
    for idx, val in series.items():
        if pd.isna(val):
            continue
        if isinstance(val, (bool, np.bool_)):
            result.at[idx] = 1 if val else 0
            continue
        if isinstance(val, (int, float, np.integer, np.floating)):
            if val == 1:
                result.at[idx] = 1
            elif val == 0:
                result.at[idx] = 0
            continue
        text = str(val).strip().lower()
        if text in {"1", "1.0", "true", "yes", "open"}:
            result.at[idx] = 1
        elif text in {"0", "0.0", "false", "no", "closed"}:
            result.at[idx] = 0
    return result


def parse_yelp_dict(value: Any) -> dict[str, Any] | None:
    """Safely parse a Yelp JSON/Python-repr dictionary string (attributes/hours).

    Returns ``None`` when the field is missing or unparseable (never coerces missing
    data to an empty dict).
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None

    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None

    return parsed if isinstance(parsed, dict) else None


def _parse_optional_bool(value: Any) -> float:
    """Parse a Yelp attribute boolean while preserving missing/unknown as NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    if isinstance(value, (bool, np.bool_)):
        return 1.0 if bool(value) else 0.0
    text = str(value).strip().lower()
    if text in _UNKNOWN_SENTINELS:
        return float("nan")
    if text in {"true", "1", "yes"}:
        return 1.0
    if text in {"false", "0", "no"}:
        return 0.0
    return float("nan")


def _clean_string_attr(value: Any) -> str | None:
    """Strip Yelp's Python-2 style ``u'...'`` quoting from categorical attribute values."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    # Remove leading u prefix and surrounding single/double quotes.
    match = re.fullmatch(r"u?['\"](.*)['\"]", text)
    if match:
        text = match.group(1).strip()
    if text.lower() in _UNKNOWN_SENTINELS:
        return None
    return text.lower()


def extract_attribute_features(attributes_series: pd.Series) -> pd.DataFrame:
    """Extract structured price range, boolean, and categorical Yelp attributes.

    Missing, ``None``, and unparseable values remain ``NaN`` / ``None`` so they are
    never conflated with ``False`` or ``0``.
    """
    parsed_dicts = attributes_series.map(parse_yelp_dict)

    records: list[dict[str, Any]] = []
    for attr in parsed_dicts:
        row: dict[str, Any] = {"price_range": np.nan}
        for col_name in BOOLEAN_ATTRIBUTE_MAP.values():
            row[col_name] = np.nan
        row["attr_alcohol"] = None
        row["attr_wifi"] = None
        row["attr_noise_level"] = None
        row["attr_attire"] = None

        if attr is not None:
            raw_price = attr.get("RestaurantsPriceRange2")
            if raw_price is not None:
                price_num = pd.to_numeric(_clean_string_attr(raw_price), errors="coerce")
                if pd.notna(price_num) and price_num in {1, 2, 3, 4}:
                    row["price_range"] = float(price_num)

            for yelp_key, col_name in BOOLEAN_ATTRIBUTE_MAP.items():
                if yelp_key in attr:
                    row[col_name] = _parse_optional_bool(attr[yelp_key])

            row["attr_alcohol"] = _clean_string_attr(attr.get("Alcohol"))
            row["attr_wifi"] = _clean_string_attr(attr.get("WiFi"))
            row["attr_noise_level"] = _clean_string_attr(attr.get("NoiseLevel"))
            row["attr_attire"] = _clean_string_attr(attr.get("RestaurantsAttire"))

        records.append(row)

    return pd.DataFrame(records, index=attributes_series.index)


def extract_hours_features(hours_series: pd.Series) -> pd.DataFrame:
    """Extract count of days listed in ``hours`` (NaN when hours are missing)."""
    days_open: list[float] = []
    for value in hours_series:
        parsed = parse_yelp_dict(value)
        if parsed is None:
            days_open.append(float("nan"))
        else:
            valid_days = sum(1 for v in parsed.values() if v is not None and str(v).strip() != "")
            days_open.append(float(valid_days))
    return pd.DataFrame({"hours_days_listed": days_open}, index=hours_series.index)


def _normalize_text_column(series: pd.Series) -> pd.Series:
    """Trim whitespace and collapse internal spaces while preserving NaN."""
    def _clean(val: Any) -> Any:
        if pd.isna(val):
            return np.nan
        text = re.sub(r"\s+", " ", str(val).strip())
        return text if text else np.nan

    return series.map(_clean)


def clean_restaurant_data(
    df: pd.DataFrame,
    *,
    return_log: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """Clean Yelp business data, filter true restaurants, and parse structured fields.

    Distinguishes missing, zero, false, and unknown values explicitly.
    When ``return_log=True``, returns ``(cleaned_df, cleaning_log)``.
    """
    log: dict[str, Any] = {"raw_rows": int(len(df))}
    cleaned = df.copy()

    # 1. Clean & validate business_id before deduplicating (prevents collapsing all NaNs).
    cleaned["business_id"] = _normalize_text_column(cleaned["business_id"])
    missing_id_mask = cleaned["business_id"].isna()
    log["dropped_missing_business_id"] = int(missing_id_mask.sum())
    cleaned = cleaned.loc[~missing_id_mask].copy()

    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset="business_id", keep="first").copy()
    log["dropped_duplicate_business_id"] = int(before_dedup - len(cleaned))

    # 2. Text normalization on key categorical columns (missing stays NaN).
    for text_col in ("name", "city", "state", "postal_code"):
        if text_col in cleaned.columns:
            cleaned[text_col] = _normalize_text_column(cleaned[text_col])
    if "state" in cleaned.columns:
        cleaned["state"] = cleaned["state"].map(
            lambda v: v.upper() if isinstance(v, str) else np.nan
        )

    # 3. Validate star ratings strictly within Yelp's [1.0, 5.0] range.
    cleaned["stars"] = pd.to_numeric(cleaned["stars"], errors="coerce")
    invalid_stars_mask = cleaned["stars"].isna() | ~cleaned["stars"].between(1.0, 5.0)
    log["dropped_invalid_stars"] = int(invalid_stars_mask.sum())
    cleaned = cleaned.loc[~invalid_stars_mask].copy()

    # Flag non-half-star ratings without silently mutating them.
    non_half_star = ~np.isclose((cleaned["stars"] * 2) % 1, 0.0)
    log["flagged_non_half_star_ratings"] = int(non_half_star.sum())

    # 4. Validate review_count (negative or non-finite values become NaN, not 0).
    cleaned["review_count"] = pd.to_numeric(cleaned["review_count"], errors="coerce")
    invalid_rc_mask = cleaned["review_count"].notna() & (
        ~np.isfinite(cleaned["review_count"]) | (cleaned["review_count"] < 0)
    )
    log["nullified_invalid_review_counts"] = int(invalid_rc_mask.sum())
    cleaned.loc[invalid_rc_mask, "review_count"] = np.nan

    # 5. Validate geographic coordinates when present (out-of-range or (0, 0) -> NaN).
    invalid_coords = 0
    if "latitude" in cleaned.columns and "longitude" in cleaned.columns:
        cleaned["latitude"] = pd.to_numeric(cleaned["latitude"], errors="coerce")
        cleaned["longitude"] = pd.to_numeric(cleaned["longitude"], errors="coerce")
        bad_lat = cleaned["latitude"].notna() & ~cleaned["latitude"].between(-90.0, 90.0)
        bad_lon = cleaned["longitude"].notna() & ~cleaned["longitude"].between(-180.0, 180.0)
        zero_island = (cleaned["latitude"] == 0.0) & (cleaned["longitude"] == 0.0)
        bad_coord_mask = bad_lat | bad_lon | zero_island
        invalid_coords = int(bad_coord_mask.sum())
        cleaned.loc[bad_coord_mask, ["latitude", "longitude"]] = np.nan
    log["nullified_invalid_coordinates"] = invalid_coords

    # 6. Normalize operational status into nullable Int64 (1=open, 0=closed, NA=unknown).
    cleaned["is_open"] = normalize_is_open(cleaned["is_open"])
    log["unknown_is_open_count"] = int(cleaned["is_open"].isna().sum())

    # 7. Exact-token restaurant filtering on categories.
    log["missing_categories_count"] = int(cleaned["categories"].isna().sum())
    category_tokens = cleaned["categories"].map(parse_category_tokens)
    restaurant_mask = category_tokens.map(
        lambda toks: any(t.lower() == "restaurants" for t in toks)
    )
    log["excluded_non_restaurants"] = int((~restaurant_mask).sum())

    restaurants = cleaned.loc[restaurant_mask].copy()
    restaurants["category_count"] = category_tokens.loc[restaurant_mask].map(len)
    restaurants = restaurants.reset_index(drop=True)

    # 8. Extract nested attributes and hours when columns are present.
    if "attributes" in restaurants.columns:
        attr_df = extract_attribute_features(restaurants["attributes"])
        restaurants = pd.concat([restaurants, attr_df], axis=1)
        log["parsed_price_range_present"] = int(restaurants["price_range"].notna().sum())

    if "hours" in restaurants.columns:
        hours_df = extract_hours_features(restaurants["hours"])
        restaurants = pd.concat([restaurants, hours_df], axis=1)
        log["parsed_hours_present"] = int(restaurants["hours_days_listed"].notna().sum())

    # Derive log-transformed review count for skewed modeling/correlation (non-negative only).
    restaurants["log_review_count"] = np.where(
        restaurants["review_count"].notna() & (restaurants["review_count"] >= 0),
        np.log1p(restaurants["review_count"]),
        np.nan,
    )

    log["cleaned_restaurant_rows"] = int(len(restaurants))

    if restaurants.empty:
        raise ValueError(
            "No restaurant records found after exact-token filtering of the 'categories' column."
        )

    logger.info(
        "Cleaned %s raw rows -> %s unique restaurants "
        "(dropped missing_id=%d, dups=%d, invalid_stars=%d, non_restaurants=%d).",
        f"{log['raw_rows']:,}",
        f"{log['cleaned_restaurant_rows']:,}",
        log["dropped_missing_business_id"],
        log["dropped_duplicate_business_id"],
        log["dropped_invalid_stars"],
        log["excluded_non_restaurants"],
    )

    if return_log:
        return restaurants, log
    return restaurants
