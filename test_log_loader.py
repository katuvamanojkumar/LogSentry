"""Unit tests for LogSentry Phase 1 data ingestion and synthetic generation."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from generate_sample_logs import generate_sample_logs
from log_loader import (
    EmptyLogFileError,
    LogFileNotFoundError,
    MalformedLogFileError,
    load_logs,
)


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_valid_csv_loads_parses_and_sorts_chronologically(tmp_path: Path) -> None:
    csv_file = _write(
        tmp_path / "valid.csv",
        "\n".join(
            [
                "timestamp,username,source_ip,source_country,success,user_agent",
                "2026-12-22T15:30:00Z,bob.martinez,192.0.2.21,us,false,Mozilla/5.0",
                "2026-12-21T09:00:00+02:00,alice.chen,192.0.2.11,GB,true,curl/8.7.1",
                "2026-12-22T10:00:00Z,alice.chen,2001:db8::1,CA,1,OpenSSH_9.7",
            ]
        ),
    )

    result = load_logs(csv_file)
    df = result.df

    assert len(df) == 3
    assert result.summary.total_rows_read == 3
    assert result.summary.total_rows_loaded == 3
    assert result.summary.rows_rejected == 0
    assert result.summary.unique_users == 2
    assert result.summary.unique_source_ips == 3
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert df["timestamp"].dt.tz is not None
    assert df["success"].dtype == bool
    assert df["timestamp"].is_monotonic_increasing

    # 2026-12-21T09:00:00+02:00 == 07:00:00Z should be first after UTC sort.
    assert df.iloc[0]["timestamp"] == pd.Timestamp("2026-12-21T07:00:00Z")
    assert df.iloc[0]["username"] == "alice.chen"
    assert df.iloc[0]["success"] is True or bool(df.iloc[0]["success"]) is True
    assert df.iloc[1]["source_ip"] == "2001:db8::1"
    assert df.iloc[2]["source_country"] == "US"
    assert bool(df.iloc[2]["success"]) is False


def test_valid_json_array_and_wrapped_object(tmp_path: Path) -> None:
    records = [
        {
            "timestamp": "2026-12-25T12:00:00Z",
            "username": "carol.patel",
            "source_ip": "198.51.100.41",
            "source_country": "GB",
            "success": True,
            "user_agent": "Safari/18.0",
        },
        {
            "timestamp": "2026-12-25T11:30:00Z",
            "username": "david.kim",
            "source_ip": "198.51.100.51",
            "source_country": "CA",
            "success": "no",
            "user_agent": "Firefox/131.0",
        },
    ]

    array_file = _write(tmp_path / "logs.json", json.dumps(records))
    wrapped_file = _write(tmp_path / "wrapped.json", json.dumps({"events": records}))

    for file_path in (array_file, wrapped_file):
        result = load_logs(file_path)
        assert result.summary.total_rows_loaded == 2
        assert result.summary.rows_rejected == 0
        assert result.df["timestamp"].is_monotonic_increasing
        assert result.df.iloc[0]["username"] == "david.kim"
        assert bool(result.df.iloc[0]["success"]) is False
        assert bool(result.df.iloc[1]["success"]) is True


def test_malformed_timestamp_rows_are_rejected_and_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    csv_file = _write(
        tmp_path / "bad_ts.csv",
        "\n".join(
            [
                "timestamp,username,source_ip,source_country,success,user_agent",
                "2026-12-21T09:00:00Z,alice.chen,192.0.2.11,US,true,Chrome",
                "not-a-timestamp,bob.martinez,192.0.2.21,US,true,Chrome",
                "123456789,carol.patel,198.51.100.41,GB,false,Safari",
                "2026-12-21T11:00:00Z,david.kim,198.51.100.51,CA,true,OpenSSH",
            ]
        ),
    )

    with caplog.at_level(logging.WARNING, logger="logsentry.log_loader"):
        result = load_logs(csv_file)

    assert result.summary.total_rows_read == 4
    assert result.summary.total_rows_loaded == 2
    assert result.summary.rows_rejected == 2
    assert len(result.rejected_rows) == 2

    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "row 2: invalid timestamp format" in logged
    assert "row 3: invalid timestamp format" in logged
    assert any("row 2:" in reason for reason in result.summary.rejection_reasons)
    assert any("row 3:" in reason for reason in result.summary.rejection_reasons)


def test_invalid_ip_boolean_and_username_rejected(tmp_path: Path) -> None:
    csv_file = _write(
        tmp_path / "bad_fields.csv",
        "\n".join(
            [
                "timestamp,username,source_ip,source_country,success,user_agent",
                "2026-12-21T09:00:00Z,alice.chen,999.0.0.1,US,true,Chrome",
                "2026-12-21T09:05:00Z,bob.martinez,192.0.2.21,US,maybe,Chrome",
                "2026-12-21T09:10:00Z,,192.0.2.22,US,false,Chrome",
                "2026-12-21T09:15:00Z,emma.wilson,198.51.100.61,DE,yes,Edge",
            ]
        ),
    )

    result = load_logs(csv_file)
    assert result.summary.total_rows_loaded == 1
    assert result.summary.rows_rejected == 3
    reasons = " | ".join(result.summary.rejection_reasons)
    assert "invalid source_ip format" in reasons
    assert "invalid boolean value for success" in reasons
    assert "missing or empty username" in reasons


def test_missing_optional_fields_do_not_crash(tmp_path: Path) -> None:
    # Optional columns omitted completely from header.
    csv_no_optional = _write(
        tmp_path / "minimal.csv",
        "\n".join(
            [
                "timestamp,username,source_ip,success",
                "2026-12-21T09:00:00Z,alice.chen,192.0.2.11,true",
                "2026-12-21T10:00:00Z,bob.martinez,192.0.2.21,false",
            ]
        ),
    )

    result = load_logs(csv_no_optional)
    assert result.summary.total_rows_loaded == 2
    assert result.summary.rows_rejected == 0
    assert "source_country" in result.df.columns
    assert "user_agent" in result.df.columns
    assert result.df["source_country"].isna().sum() == 2
    assert result.df["user_agent"].isna().sum() == 2
    assert result.summary.missing_optional_counts == {
        "source_country": 2,
        "user_agent": 2,
    }


def test_all_rows_invalid_returns_empty_dataframe(tmp_path: Path) -> None:
    csv_file = _write(
        tmp_path / "all_bad.csv",
        "\n".join(
            [
                "timestamp,username,source_ip,success",
                "bad-date,alice.chen,999.999.1.1,nope",
            ]
        ),
    )

    result = load_logs(csv_file)
    assert len(result.df) == 0
    assert result.summary.total_rows_read == 1
    assert result.summary.total_rows_loaded == 0
    assert result.summary.rows_rejected == 1
    assert result.summary.date_range_start is None
    assert result.summary.unique_users == 0


def test_empty_files_raise_clear_no_data_message(tmp_path: Path) -> None:
    zero_byte = _write(tmp_path / "empty.csv", "")
    whitespace = _write(tmp_path / "space.csv", "   \n\t\n")
    header_only = _write(
        tmp_path / "header_only.csv",
        "timestamp,username,source_ip,source_country,success,user_agent\n",
    )
    empty_json = _write(tmp_path / "empty.json", "[]")

    for bad_file in (zero_byte, whitespace, header_only, empty_json):
        with pytest.raises(EmptyLogFileError, match="(?i)no data to process"):
            load_logs(bad_file)


def test_non_csv_json_and_malformed_files_raise_clear_error(tmp_path: Path) -> None:
    plain_text = _write(tmp_path / "notes.txt", "This is just plain prose with no structure.")
    fake_csv = _write(tmp_path / "fake.csv", "definitely not a csv file at all")
    wrong_headers = _write(tmp_path / "wrong.csv", "col_a,col_b,col_c\n1,2,3\n")
    broken_json = _write(tmp_path / "broken.json", "{not valid json")
    html_file = _write(tmp_path / "page.csv", "<html><body>hello</body></html>")
    binary_file = tmp_path / "blob.bin"
    binary_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    for bad_file in (
        plain_text,
        fake_csv,
        wrong_headers,
        broken_json,
        html_file,
        binary_file,
    ):
        with pytest.raises(MalformedLogFileError):
            load_logs(bad_file)


def test_missing_file_raises_clear_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(LogFileNotFoundError, match="not found"):
        load_logs(missing)


def test_generated_sample_dataset_contains_expected_anomalies(tmp_path: Path) -> None:
    output = generate_sample_logs(tmp_path / "sample_logs.csv")
    result = load_logs(output)
    df = result.df

    assert result.summary.total_rows_loaded > 150
    assert result.summary.rows_rejected == 3
    assert df["timestamp"].is_monotonic_increasing

    # 1. Brute-force burst: >=15 failed logins from a single IP within 10 minutes
    attacker_df = df[(df["source_ip"] == "203.0.113.250") & (~df["success"])]
    assert len(attacker_df) == 18
    assert (attacker_df["timestamp"].max() - attacker_df["timestamp"].min()) < pd.Timedelta(
        minutes=10
    )

    # 2. Impossible travel: carol.patel logs in from GB and JP within 1 hour
    carol = df[(df["username"] == "carol.patel") & (df["success"])]
    gb_ts = carol[carol["source_country"] == "GB"]["timestamp"]
    jp_ts = carol[carol["source_country"] == "JP"]["timestamp"]
    assert not jp_ts.empty
    min_gap = min(abs(j - g) for j in jp_ts for g in gb_ts)
    assert min_gap < pd.Timedelta(hours=1)

    # 3. Off-hours login: david.kim logs in at 3 AM UTC
    david_3am = df[(df["username"] == "david.kim") & (df["timestamp"].dt.hour == 3)]
    assert len(david_3am) == 1


def test_main_cli_handles_missing_custom_file_without_traceback(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent.csv"
    proc = subprocess.run(
        [sys.executable, "main.py", "--file", str(missing)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "Error:" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_adversarial_inputs_raise_clean_malformed_error(tmp_path: Path) -> None:
    nested_json = _write(tmp_path / "nested.json", "[" * 2000 + "]" * 2000)
    with pytest.raises(MalformedLogFileError, match="nesting depth"):
        load_logs(nested_json)

    huge_int_json = _write(
        tmp_path / "huge_int.json",
        '[{"timestamp":"2026-12-21T09:00:00Z","username":"a","source_ip":"192.0.2.1","success":'
        + "9" * 5000
        + "}]",
    )
    with pytest.raises(MalformedLogFileError, match="invalid or oversized value"):
        load_logs(huge_int_json)

    wide_csv = _write(
        tmp_path / "wide.csv",
        "timestamp,username,source_ip,success,"
        + ",".join(f"c{i}" for i in range(200))
        + "\n2026-12-21T09:00:00Z,alice,192.0.2.1,true,"
        + ",".join(["x"] * 200)
        + "\n",
    )
    with pytest.raises(MalformedLogFileError, match="maximum supported"):
        load_logs(wide_csv)

    huge_cell_csv = _write(
        tmp_path / "huge_cell.csv",
        "timestamp,username,source_ip,success,user_agent\n"
        + "2026-12-21T09:00:00Z,alice,192.0.2.1,true,"
        + "A" * 200000
        + "\n",
    )
    with pytest.raises(MalformedLogFileError, match="CSV parsing error"):
        load_logs(huge_cell_csv)

    oversized_file = _write(tmp_path / "big.csv", "a,b\n1,2\n" * 100)
    with pytest.raises(MalformedLogFileError, match="maximum supported size"):
        load_logs(oversized_file, max_file_size_bytes=128)

