"""Log ingestion, validation, and baseline parsing module for LogSentry (Phase 1).

Loads CSV or JSON authentication logs, validates and normalizes every row
without crashing on malformed records, sorts valid events chronologically by
UTC timestamp, and produces a structured data quality summary.
"""

from __future__ import annotations

import csv
import io
import ipaddress
import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger("logsentry.log_loader")

REQUIRED_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "username",
    "source_ip",
    "success",
)

OPTIONAL_COLUMNS: tuple[str, ...] = (
    "source_country",
    "user_agent",
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "username",
    "source_ip",
    "source_country",
    "success",
    "user_agent",
)

_TRUE_VALUES: frozenset[str] = frozenset({"true", "1", "yes", "y", "t"})
_FALSE_VALUES: frozenset[str] = frozenset({"false", "0", "no", "n", "f"})
_NUMERIC_ONLY_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_JSON_CONTAINER_KEYS: tuple[str, ...] = ("logs", "events", "records", "data")

# Safety limits to guard against accidental or adversarial local files.
DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MAX_CSV_COLUMNS = 128


class LogLoadError(Exception):
    """Base error for unrecoverable log loading failures."""


class LogFileNotFoundError(LogLoadError):
    """Raised when the requested log file does not exist or is not a file."""


class EmptyLogFileError(LogLoadError):
    """Raised when the log file has no data rows to process."""


class MalformedLogFileError(LogLoadError):
    """Raised when the file is not valid CSV/JSON log data."""


@dataclass(frozen=True)
class RejectedRow:
    """Details for a single log row rejected during validation."""

    row_number: int
    reason: str
    raw_data: dict[str, Any] = field(default_factory=dict)

    def format(self) -> str:
        return f"row {self.row_number}: {self.reason}"


@dataclass(frozen=True)
class DataQualitySummary:
    """Summary metrics computed after loading and validating a log file."""

    source_file: str
    total_rows_read: int
    total_rows_loaded: int
    rows_rejected: int
    rejection_reasons: list[str]
    date_range_start: pd.Timestamp | None
    date_range_end: pd.Timestamp | None
    unique_users: int
    unique_source_ips: int
    missing_optional_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "total_rows_read": self.total_rows_read,
            "total_rows_loaded": self.total_rows_loaded,
            "rows_rejected": self.rows_rejected,
            "rejection_reasons": list(self.rejection_reasons),
            "date_range_start": (
                self.date_range_start.isoformat()
                if self.date_range_start is not None
                else None
            ),
            "date_range_end": (
                self.date_range_end.isoformat()
                if self.date_range_end is not None
                else None
            ),
            "unique_users": self.unique_users,
            "unique_source_ips": self.unique_source_ips,
            "missing_optional_counts": dict(self.missing_optional_counts),
        }

    def format_report(self) -> str:
        if self.date_range_start is not None and self.date_range_end is not None:
            date_range = (
                f"{self.date_range_start.strftime('%Y-%m-%d %H:%M:%S UTC')} "
                f"to {self.date_range_end.strftime('%Y-%m-%d %H:%M:%S UTC')}"
            )
        else:
            date_range = "N/A (no valid rows loaded)"

        lines = [
            "=== LogSentry Data Quality Summary ===",
            f"Source file       : {self.source_file}",
            f"Total rows read   : {self.total_rows_read}",
            f"Total rows loaded : {self.total_rows_loaded}",
            f"Rows rejected     : {self.rows_rejected}",
            f"Date range        : {date_range}",
            f"Unique users      : {self.unique_users}",
            f"Unique source IPs : {self.unique_source_ips}",
        ]

        if self.missing_optional_counts:
            missing_parts = [
                f"{col}={count}" for col, count in self.missing_optional_counts.items()
            ]
            lines.append(f"Missing optional  : {', '.join(missing_parts)}")

        if self.rejection_reasons:
            lines.append("Rejected row details:")
            for entry in self.rejection_reasons:
                lines.append(f"  - {entry}")

        lines.append("======================================")
        return "\n".join(lines)


@dataclass
class LogLoadResult:
    """Output bundle returned by :func:`load_logs`."""

    df: pd.DataFrame
    rejected_rows: list[RejectedRow]
    summary: DataQualitySummary


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return False


def _normalize_column_name(name: str) -> str:
    return name.strip().lower().lstrip("\ufeff")


def parse_timestamp(value: Any) -> pd.Timestamp | None:
    """Parse a timestamp value into a UTC timezone-aware pandas Timestamp."""
    if _is_missing(value):
        return None
    if isinstance(value, (bool, int, float)):
        return None

    text = str(value).strip()
    if _NUMERIC_ONLY_RE.match(text):
        return None

    try:
        ts = pd.to_datetime(text, utc=True, errors="raise")
    except (ValueError, TypeError, OverflowError):
        return None

    if pd.isna(ts):
        return None
    return ts


def parse_boolean(value: Any) -> bool | None:
    """Parse common boolean representations strictly; reject ambiguous values."""
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    if isinstance(value, float):
        if value == 1.0:
            return True
        if value == 0.0:
            return False
        return None

    text = str(value).strip().lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    return None


def validate_ip(value: Any) -> str | None:
    """Validate an IPv4 or IPv6 address and return its canonical string form."""
    if _is_missing(value):
        return None
    if isinstance(value, (bool, int, float)):
        return None

    text = str(value).strip()
    try:
        return str(ipaddress.ip_address(text))
    except ValueError:
        return None


def parse_username(value: Any) -> str | None:
    """Validate that username is present and non-empty after stripping."""
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        return None

    text = str(value).strip()
    return text if text else None


def normalize_optional_field(column: str, value: Any) -> str | None:
    """Normalize an optional string field; return None if absent/blank."""
    if _is_missing(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if column == "source_country":
        return text.upper()
    return text


def _read_raw_text(
    path: Path,
    *,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> str:
    if not path.exists():
        raise LogFileNotFoundError(f"Log file not found: '{path}'.")
    if not path.is_file():
        raise LogFileNotFoundError(f"Path is not a file: '{path}'.")

    file_size = path.stat().st_size
    if file_size == 0:
        raise EmptyLogFileError(
            f"No data to process: log file '{path}' is empty."
        )
    if file_size > max_file_size_bytes:
        limit_mb = max_file_size_bytes / (1024 * 1024)
        raise MalformedLogFileError(
            f"Log file '{path}' exceeds maximum supported size ({limit_mb:.1f} MiB)."
        )

    raw_bytes = path.read_bytes()
    if len(raw_bytes) == 0:
        raise EmptyLogFileError(
            f"No data to process: log file '{path}' is empty."
        )

    if b"\x00" in raw_bytes[:4096]:
        raise MalformedLogFileError(
            f"Malformed log file '{path}': file appears to be binary, not CSV or JSON."
        )

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise MalformedLogFileError(
            f"Malformed log file '{path}': file is not valid UTF-8 text ({exc.reason})."
        ) from exc

    if not text.strip():
        raise EmptyLogFileError(
            f"No data to process: log file '{path}' contains only whitespace."
        )
    return text


def _parse_json_records(text: str, path: Path) -> list[tuple[int, dict[str, Any]]]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MalformedLogFileError(
            f"Malformed JSON file '{path}': {exc.msg} (line {exc.lineno}, column {exc.colno})."
        ) from exc
    except RecursionError as exc:
        raise MalformedLogFileError(
            f"Malformed JSON file '{path}': nesting depth exceeds safe parser limits."
        ) from exc
    except ValueError as exc:
        raise MalformedLogFileError(
            f"Malformed JSON file '{path}': invalid or oversized value ({exc})."
        ) from exc

    records: Any = payload
    if isinstance(payload, dict):
        for key in _JSON_CONTAINER_KEYS:
            if key in payload and isinstance(payload[key], list):
                records = payload[key]
                break
        else:
            raise MalformedLogFileError(
                f"Malformed JSON file '{path}': expected a list of log objects "
                f"(or an object containing one of {_JSON_CONTAINER_KEYS})."
            )

    if not isinstance(records, list):
        raise MalformedLogFileError(
            f"Malformed JSON file '{path}': top-level JSON value must be a list of objects."
        )

    if len(records) == 0:
        raise EmptyLogFileError(
            f"No data to process: JSON log file '{path}' contains 0 records."
        )

    indexed: list[tuple[int, dict[str, Any]]] = []
    found_columns: set[str] = set()
    for idx, item in enumerate(records, start=1):
        if isinstance(item, dict):
            normalized = {
                _normalize_column_name(str(k)): v for k, v in item.items()
            }
            found_columns.update(normalized.keys())
            indexed.append((idx, normalized))
        else:
            indexed.append((idx, {"__invalid_record__": item}))

    if found_columns and not set(REQUIRED_COLUMNS).issubset(found_columns):
        missing = [c for c in REQUIRED_COLUMNS if c not in found_columns]
        # Keep processing only if at least some required schema is present?
        # No: wildly wrong JSON schemas (e.g. [{"foo": 1}]) should fail loudly.
        raise MalformedLogFileError(
            f"Malformed JSON file '{path}': missing required fields {missing}. "
            f"Found fields: {sorted(found_columns)}."
        )
    if not found_columns:
        raise MalformedLogFileError(
            f"Malformed JSON file '{path}': list elements must be JSON log objects."
        )

    return indexed


def _parse_csv_records(
    text: str,
    path: Path,
    *,
    max_csv_columns: int = DEFAULT_MAX_CSV_COLUMNS,
) -> list[tuple[int, dict[str, Any]]]:
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        raise MalformedLogFileError(
            f"Malformed CSV file '{path}': content appears to be JSON, not CSV."
        )
    if stripped.startswith("<"):
        raise MalformedLogFileError(
            f"Malformed CSV file '{path}': content appears to be HTML/XML, not CSV."
        )

    stream = io.StringIO(text, newline="")
    reader = csv.reader(stream)
    try:
        raw_header = next(reader)
    except StopIteration as exc:
        raise EmptyLogFileError(
            f"No data to process: CSV file '{path}' is empty."
        ) from exc
    except csv.Error as exc:
        raise MalformedLogFileError(
            f"Malformed CSV file '{path}': unable to parse header ({exc})."
        ) from exc

    if len(raw_header) < 2:
        raise MalformedLogFileError(
            f"Malformed CSV file '{path}': header does not appear to be comma-separated CSV."
        )

    if len(raw_header) > max_csv_columns:
        raise MalformedLogFileError(
            f"Malformed CSV file '{path}': header has {len(raw_header)} columns "
            f"(maximum supported: {max_csv_columns})."
        )

    headers = [_normalize_column_name(col) for col in raw_header]
    if any(col == "" for col in headers):
        raise MalformedLogFileError(
            f"Malformed CSV file '{path}': header contains empty column name(s)."
        )

    if len(set(headers)) != len(headers):
        raise MalformedLogFileError(
            f"Malformed CSV file '{path}': header contains duplicate column name(s)."
        )

    missing_required = [col for col in REQUIRED_COLUMNS if col not in headers]
    if missing_required:
        raise MalformedLogFileError(
            f"Malformed CSV file '{path}': missing required column(s) {missing_required}. "
            f"Found columns: {headers}."
        )

    records: list[tuple[int, dict[str, Any]]] = []
    try:
        for row_num, values in enumerate(reader, start=1):
            # Skip completely blank trailing/spacer lines.
            if not values or all(cell.strip() == "" for cell in values):
                continue
            if len(values) != len(headers):
                records.append(
                    (
                        row_num,
                        {
                            "__column_mismatch__": (
                                f"expected {len(headers)} columns, got {len(values)}"
                            ),
                            "__raw_values__": values,
                        },
                    )
                )
                continue
            records.append((row_num, dict(zip(headers, values))))
    except csv.Error as exc:
        raise MalformedLogFileError(
            f"Malformed CSV file '{path}': CSV parsing error ({exc})."
        ) from exc

    if not records:
        raise EmptyLogFileError(
            f"No data to process: CSV file '{path}' contains headers only and no log rows."
        )

    return records


def _load_raw_records(
    path: Path,
    *,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    max_csv_columns: int = DEFAULT_MAX_CSV_COLUMNS,
) -> list[tuple[int, dict[str, Any]]]:
    text = _read_raw_text(path, max_file_size_bytes=max_file_size_bytes)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return _parse_csv_records(text, path, max_csv_columns=max_csv_columns)
    if suffix == ".json":
        return _parse_json_records(text, path)

    # For unexpected extensions, only allow if content strictly parses as valid
    # JSON or CSV matching the required log schema; otherwise fail clearly.
    stripped = text.lstrip()
    if stripped.startswith("[") or stripped.startswith("{"):
        return _parse_json_records(text, path)
    if "," in stripped.splitlines()[0]:
        return _parse_csv_records(text, path, max_csv_columns=max_csv_columns)

    raise MalformedLogFileError(
        f"Unsupported or malformed file '{path}': expected valid CSV or JSON log data."
    )


def _validate_row(
    row_number: int,
    raw: dict[str, Any],
) -> tuple[dict[str, Any] | None, RejectedRow | None]:
    if "__invalid_record__" in raw:
        return None, RejectedRow(
            row_number=row_number,
            reason="record is not a JSON object",
            raw_data={"value": raw["__invalid_record__"]},
        )

    if "__column_mismatch__" in raw:
        return None, RejectedRow(
            row_number=row_number,
            reason=f"malformed CSV row ({raw['__column_mismatch__']})",
            raw_data={"values": raw.get("__raw_values__")},
        )

    reasons: list[str] = []

    raw_ts = raw.get("timestamp")
    timestamp = parse_timestamp(raw_ts)
    if timestamp is None:
        reasons.append(f"invalid timestamp format ({raw_ts!r})")

    raw_user = raw.get("username")
    username = parse_username(raw_user)
    if username is None:
        reasons.append(f"missing or empty username ({raw_user!r})")

    raw_ip = raw.get("source_ip")
    source_ip = validate_ip(raw_ip)
    if source_ip is None:
        reasons.append(f"invalid source_ip format ({raw_ip!r})")

    raw_success = raw.get("success")
    success = parse_boolean(raw_success)
    if success is None:
        reasons.append(f"invalid boolean value for success ({raw_success!r})")

    if reasons:
        return None, RejectedRow(
            row_number=row_number,
            reason="; ".join(reasons),
            raw_data=dict(raw),
        )

    record = {
        "timestamp": timestamp,
        "username": username,
        "source_ip": source_ip,
        "source_country": normalize_optional_field(
            "source_country", raw.get("source_country")
        ),
        "success": success,
        "user_agent": normalize_optional_field("user_agent", raw.get("user_agent")),
    }
    return record, None


def _build_empty_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
            "username": pd.Series(dtype="object"),
            "source_ip": pd.Series(dtype="object"),
            "source_country": pd.Series(dtype="object"),
            "success": pd.Series(dtype="bool"),
            "user_agent": pd.Series(dtype="object"),
        }
    )


def load_logs(
    file_path: str | Path,
    *,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    max_csv_columns: int = DEFAULT_MAX_CSV_COLUMNS,
) -> LogLoadResult:
    """Load, validate, normalize, and chronologically sort CSV/JSON login logs.

    Raises:
        LogFileNotFoundError: File does not exist or is not a regular file.
        EmptyLogFileError: File contains no data rows to process.
        MalformedLogFileError: File is not valid CSV/JSON, exceeds safety limits,
            or lacks required schema.
    """
    path = Path(file_path)
    raw_records = _load_raw_records(
        path,
        max_file_size_bytes=max_file_size_bytes,
        max_csv_columns=max_csv_columns,
    )

    valid_rows: list[dict[str, Any]] = []
    rejected_rows: list[RejectedRow] = []

    for row_number, raw in raw_records:
        cleaned, rejected = _validate_row(row_number, raw)
        if rejected is not None:
            rejected_rows.append(rejected)
            logger.warning("%s", rejected.format())
        elif cleaned is not None:
            valid_rows.append(cleaned)

    if valid_rows:
        df = pd.DataFrame(valid_rows, columns=list(OUTPUT_COLUMNS))
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["success"] = df["success"].astype("bool")
        df = df.sort_values("timestamp", ascending=True, kind="mergesort").reset_index(
            drop=True
        )
        date_start: pd.Timestamp | None = df["timestamp"].iloc[0]
        date_end: pd.Timestamp | None = df["timestamp"].iloc[-1]
        unique_users = int(df["username"].nunique())
        unique_ips = int(df["source_ip"].nunique())
        missing_optional = {
            col: int(df[col].isna().sum()) for col in OPTIONAL_COLUMNS
        }
    else:
        df = _build_empty_dataframe()
        date_start = None
        date_end = None
        unique_users = 0
        unique_ips = 0
        missing_optional = {col: 0 for col in OPTIONAL_COLUMNS}
        logger.warning("No valid log rows remained after validation for '%s'.", path)

    summary = DataQualitySummary(
        source_file=str(path),
        total_rows_read=len(raw_records),
        total_rows_loaded=len(df),
        rows_rejected=len(rejected_rows),
        rejection_reasons=[item.format() for item in rejected_rows],
        date_range_start=date_start,
        date_range_end=date_end,
        unique_users=unique_users,
        unique_source_ips=unique_ips,
        missing_optional_counts=missing_optional,
    )

    return LogLoadResult(df=df, rejected_rows=rejected_rows, summary=summary)


def print_quality_summary(summary: DataQualitySummary) -> None:
    """Print the formatted data quality summary to stdout."""
    print(summary.format_report())
