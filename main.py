"""Entry point for LogSentry Phase 1: Data Ingestion + Baseline Parsing.

If the default sample dataset (sample_logs.csv) does not exist, generates it
first, loads and validates it with log_loader.py, and prints the data quality
summary. Errors are reported cleanly without raw tracebacks.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from anomaly_model import DEFAULT_SCORE_THRESHOLD, score_anomalies
from combined_analysis import combine_findings, format_combined_report
from detectors import (
    DEFAULT_BRUTE_FORCE_THRESHOLD,
    DEFAULT_BRUTE_FORCE_WINDOW_MINUTES,
    DEFAULT_IMPOSSIBLE_TRAVEL_WINDOW_MINUTES,
    DEFAULT_OFF_HOURS_BUFFER_HOURS,
    DEFAULT_OFF_HOURS_PERCENTILE_RANGE,
    format_findings_report,
    run_all_detectors,
)
from generate_sample_logs import DEFAULT_OUTPUT_PATH, generate_sample_logs
from log_loader import LogLoadError, load_logs, print_quality_summary


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LogSentry: generate (if needed), ingest, validate, and detect anomalies."
    )
    parser.add_argument(
        "-f",
        "--file",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to the CSV or JSON log file to load (default: sample_logs.csv).",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate the synthetic sample dataset before loading.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="When generating sample data, omit intentionally malformed test rows.",
    )
    parser.add_argument(
        "--brute-force-threshold",
        type=int,
        default=DEFAULT_BRUTE_FORCE_THRESHOLD,
        help="Failed login attempts required to trigger brute-force alert (default: 5).",
    )
    parser.add_argument(
        "--brute-force-window",
        type=float,
        default=DEFAULT_BRUTE_FORCE_WINDOW_MINUTES,
        help="Sliding window in minutes for brute-force detection (default: 10).",
    )
    parser.add_argument(
        "--off-hours-buffer",
        type=float,
        default=DEFAULT_OFF_HOURS_BUFFER_HOURS,
        help="Grace buffer in hours beyond middle 90%% normal range (default: 1.0).",
    )
    parser.add_argument(
        "--travel-window",
        type=float,
        default=DEFAULT_IMPOSSIBLE_TRAVEL_WINDOW_MINUTES,
        help="Max minutes between country changes before flagging impossible travel (default: 60).",
    )
    parser.add_argument(
        "--ml-threshold",
        type=float,
        default=DEFAULT_SCORE_THRESHOLD,
        help="0-100 Isolation Forest anomaly score threshold for ML flagging (default: 65.0).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    args = _parse_args(argv)
    target_path: Path = args.file

    if args.regenerate or (
        not target_path.exists() and target_path == DEFAULT_OUTPUT_PATH
    ):
        print(f"Generating synthetic sample logs at '{target_path}'...")
        generate_sample_logs(
            target_path,
            include_malformed=not args.clean,
        )

    try:
        result = load_logs(target_path)
    except LogLoadError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print()
    print_quality_summary(result.summary)
    print()
    print(f"DataFrame shape: {result.df.shape[0]} rows x {result.df.shape[1]} columns")
    print(
        f"Chronologically sorted: {bool(result.df['timestamp'].is_monotonic_increasing)}"
    )
    print("Column dtypes:")
    for col, dtype in result.df.dtypes.items():
        print(f"  - {col}: {dtype}")

    findings = run_all_detectors(
        result.df,
        brute_force_threshold=args.brute_force_threshold,
        brute_force_window_minutes=args.brute_force_window,
        off_hours_percentile_range=DEFAULT_OFF_HOURS_PERCENTILE_RANGE,
        off_hours_buffer_hours=args.off_hours_buffer,
        impossible_travel_window_minutes=args.travel_window,
    )
    print()
    print(format_findings_report(result.df, findings))

    ml_result = score_anomalies(
        result.df,
        score_threshold=args.ml_threshold,
    )
    combined_df = combine_findings(result.df, findings, ml_result)
    print()
    print(format_combined_report(combined_df, ml_result))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
