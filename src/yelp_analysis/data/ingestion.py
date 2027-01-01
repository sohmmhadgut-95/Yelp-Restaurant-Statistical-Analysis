"""Multi-format data ingestion with schema validation and chunked loading."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from yelp_analysis.data.validation import validate_schema
from yelp_analysis.utils.config import REQUIRED_COLUMNS
from yelp_analysis.utils.logging_utils import get_logger

logger = get_logger("data.ingestion")

SUPPORTED_EXTENSIONS = frozenset(
    {".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".xlsx", ".xls", ".parquet", ".pq"}
)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names and drop spurious unnamed index columns."""
    normalized = df.copy()
    normalized.columns = normalized.columns.astype(str).str.strip().str.lower()
    unnamed_cols = [col for col in normalized.columns if col.startswith("unnamed:")]
    if unnamed_cols:
        logger.info("Dropping spurious export columns: %s", unnamed_cols)
        normalized = normalized.drop(columns=unnamed_cols)
    return normalized


def _iter_jsonl_records(
    path: Path,
    encoding: str = "utf-8",
    on_bad_lines: str = "skip",
) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line-by-line from a JSONL/NDJSON file."""
    bad_lines = 0
    with path.open("r", encoding=encoding) as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                bad_lines += 1
                if on_bad_lines == "raise":
                    raise ValueError(f"Malformed JSON at {path}:{line_no}: {exc}") from exc
                logger.warning("Skipping malformed JSON line %d in %s: %s", line_no, path, exc)
                continue
            if not isinstance(record, dict):
                bad_lines += 1
                if on_bad_lines == "raise":
                    raise ValueError(f"Expected JSON object at {path}:{line_no}, got {type(record).__name__}.")
                logger.warning("Skipping non-object JSON line %d in %s.", line_no, path)
                continue
            yield record
    if bad_lines:
        logger.warning("Total malformed/skipped lines in %s: %d", path, bad_lines)


def _read_jsonl(
    path: Path,
    chunk_size: int | None = None,
    usecols: list[str] | None = None,
    on_bad_lines: str = "skip",
) -> pd.DataFrame:
    """Load JSONL/NDJSON into a DataFrame, optionally filtering columns per batch."""
    batch_size = chunk_size or 50_000
    frames: list[pd.DataFrame] = []
    batch: list[dict[str, Any]] = []
    keep = {c.strip().lower() for c in usecols} if usecols else None
    total_rows = 0

    for record in _iter_jsonl_records(path, on_bad_lines=on_bad_lines):
        if keep is not None:
            record = {k: v for k, v in record.items() if str(k).strip().lower() in keep}
        batch.append(record)
        if len(batch) >= batch_size:
            frames.append(pd.DataFrame.from_records(batch))
            total_rows += len(batch)
            logger.debug("Streamed %s JSONL records from %s...", f"{total_rows:,}", path.name)
            batch.clear()

    if batch:
        frames.append(pd.DataFrame.from_records(batch))
        total_rows += len(batch)

    if not frames:
        raise ValueError(f"No valid JSON records found in {path}.")
    return pd.concat(frames, ignore_index=True)


def _read_json(path: Path, chunk_size: int | None = None) -> pd.DataFrame:
    """Load a JSON array/object file, falling back to JSONL if newline-delimited."""
    try:
        return pd.read_json(path)
    except ValueError as err:
        if "Trailing data" in str(err):
            logger.info("%s appears newline-delimited; retrying as JSONL.", path.name)
            return _read_jsonl(path, chunk_size=chunk_size)
        raise


def _read_csv(
    path: Path,
    sep: str = ",",
    chunk_size: int | None = None,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """Load CSV/TSV with optional chunked reading and Python-parser fallback."""
    common_kwargs: dict[str, Any] = {"sep": sep, "low_memory": False}
    if usecols:
        common_kwargs["usecols"] = lambda c: str(c).strip().lower() in {
            u.strip().lower() for u in usecols
        }

    try:
        if chunk_size:
            chunks: list[pd.DataFrame] = []
            for idx, chunk in enumerate(
                pd.read_csv(path, chunksize=chunk_size, **common_kwargs), start=1
            ):
                chunks.append(chunk)
                logger.debug("Loaded CSV chunk %d (%s rows) from %s.", idx, f"{len(chunk):,}", path.name)
            return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        return pd.read_csv(path, **common_kwargs)
    except pd.errors.ParserError as err:
        logger.warning(
            "Standard C CSV parser failed for %s (%s). Retrying with Python parser...",
            path,
            err,
        )
        fallback_kwargs = {"sep": sep, "engine": "python", "on_bad_lines": "warn"}
        if usecols:
            fallback_kwargs["usecols"] = common_kwargs["usecols"]
        if chunk_size:
            chunks = list(pd.read_csv(path, chunksize=chunk_size, **fallback_kwargs))
            return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        return pd.read_csv(path, **fallback_kwargs)


def _read_excel(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    """Load Excel workbook (first sheet) with a clear error if openpyxl is missing."""
    try:
        return pd.read_excel(path, usecols=usecols)
    except ImportError as err:
        raise ImportError(
            "Reading Excel files requires 'openpyxl'. Install with: pip install openpyxl"
        ) from err


def _read_parquet(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    """Load Parquet file with a clear error if pyarrow is missing."""
    try:
        return pd.read_parquet(path, columns=usecols)
    except ImportError as err:
        raise ImportError(
            "Reading Parquet files requires 'pyarrow'. Install with: pip install pyarrow"
        ) from err


def load_dataset(
    path: Path | str,
    required_columns: Iterable[str] | None = None,
    usecols: list[str] | None = None,
    chunk_size: int | None = None,
    on_bad_lines: str = "skip",
) -> pd.DataFrame:
    """Load a tabular dataset from CSV, TSV, JSON, JSONL/NDJSON, Excel, or Parquet."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {data_path}. "
            "Place your dataset at data/raw/restaurants.csv (or ./restaurants.csv) "
            "or pass --input <path>."
        )
    if not data_path.is_file():
        raise ValueError(f"Input path is not a file: {data_path}")

    suffix = data_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{suffix}' for {data_path}. "
            f"Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    logger.info("Loading dataset from %s (format: %s)...", data_path, suffix)
    if suffix == ".csv":
        df = _read_csv(data_path, sep=",", chunk_size=chunk_size, usecols=usecols)
    elif suffix == ".tsv":
        df = _read_csv(data_path, sep="\t", chunk_size=chunk_size, usecols=usecols)
    elif suffix in {".jsonl", ".ndjson"}:
        df = _read_jsonl(
            data_path, chunk_size=chunk_size, usecols=usecols, on_bad_lines=on_bad_lines
        )
    elif suffix == ".json":
        df = _read_json(data_path, chunk_size=chunk_size)
    elif suffix in {".xlsx", ".xls"}:
        df = _read_excel(data_path, usecols=usecols)
    else:
        df = _read_parquet(data_path, usecols=usecols)

    df = _normalize_columns(df)
    if required_columns is not None:
        validate_schema(df, required_columns=required_columns, dataset_name=data_path.name)

    logger.info("Loaded %s rows x %d columns from %s.", f"{len(df):,}", len(df.columns), data_path.name)
    return df


def load_raw_data(
    data_path: Path | str,
    chunk_size: int | None = None,
) -> pd.DataFrame:
    """Load the primary Yelp business dataset and validate its required schema."""
    return load_dataset(
        path=data_path,
        required_columns=REQUIRED_COLUMNS,
        chunk_size=chunk_size,
    )
