"""Unit tests and ground-truth validation for LogSentry Phase 2 detectors."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from detectors import (
    SEVERITY_ORDER,
    compute_flag_stats,
    detect_brute_force,
    detect_impossible_travel,
    detect_off_hours_logins,
    findings_to_dataframe,
    run_all_detectors,
)
from generate_sample_logs import generate_sample_logs
from log_loader import load_logs


def _make_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["success"] = df["success"].astype("bool")
    return df.sort_values("timestamp").reset_index(drop=True)


def test_brute_force_detects_configurable_threshold_and_window() -> None:
    rows = [
        {
            "timestamp": f"2026-12-21T10:0{i}:00Z",
            "username": "alice.chen",
            "source_ip": "203.0.113.200",
            "source_country": "US",
            "success": False,
            "user_agent": "curl/8.7.1",
        }
        for i in range(4)
    ]
    df = _make_df(rows)

    # 4 failures should NOT trigger threshold=5, but SHOULD trigger threshold=4.
    assert detect_brute_force(df, threshold=5, window_minutes=10) == []

    findings = detect_brute_force(df, threshold=4, window_minutes=10)
    assert len(findings) == 2  # source_ip and username
    assert {f.affected_user_or_ip for f in findings} == {
        "source_ip=203.0.113.200",
        "username=alice.chen",
    }
    assert all(f.rule_name == "brute_force" and f.severity == "High" for f in findings)
    assert all("4 failed login attempts" in f.details for f in findings)

    # Tight window of 2 minutes cannot hold 4 attempts spaced 1 minute apart.
    assert detect_brute_force(df, threshold=4, window_minutes=2) == []


def test_brute_force_merges_continuous_burst_into_one_alert() -> None:
    rows = [
        {
            "timestamp": f"2026-12-21T12:00:{i * 5:02d}Z",
            "username": "bob.martinez",
            "source_ip": "203.0.113.250",
            "source_country": "RU",
            "success": False,
            "user_agent": "python-requests/2.32.3",
        }
        for i in range(10)
    ]
    df = _make_df(rows)

    findings = detect_brute_force(df, threshold=5, window_minutes=10, group_by=("source_ip",))
    assert len(findings) == 1
    assert "10 failed login attempts" in findings[0].details


def test_off_hours_detects_3am_outlier_and_ignores_normal_hours() -> None:
    rows = []
    for day in range(1, 11):
        rows.append(
            {
                "timestamp": f"2026-12-{day:02d}T09:30:00Z",
                "username": "david.kim",
                "source_ip": "198.51.100.51",
                "source_country": "CA",
                "success": True,
                "user_agent": "OpenSSH_9.7p1",
            }
        )
        rows.append(
            {
                "timestamp": f"2026-12-{day:02d}T16:30:00Z",
                "username": "david.kim",
                "source_ip": "198.51.100.51",
                "source_country": "CA",
                "success": True,
                "user_agent": "OpenSSH_9.7p1",
            }
        )
    # Add one clearly anomalous 3:15 AM login.
    rows.append(
        {
            "timestamp": "2026-12-11T03:15:00Z",
            "username": "david.kim",
            "source_ip": "198.51.100.51",
            "source_country": "CA",
            "success": True,
            "user_agent": "OpenSSH_9.7p1",
        }
    )
    df = _make_df(rows)

    findings = detect_off_hours_logins(df)
    assert len(findings) == 1
    finding = findings[0]
    assert finding.rule_name == "off_hours_login"
    assert finding.severity == "Medium"
    assert finding.affected_user_or_ip == "username=david.kim"
    assert finding.primary_timestamp == pd.Timestamp("2026-12-11T03:15:00Z")
    assert "normal range" in finding.details


def test_impossible_travel_handles_missing_country_and_threshold() -> None:
    df = _make_df(
        [
            {
                "timestamp": "2026-12-24T14:00:00Z",
                "username": "carol.patel",
                "source_ip": "198.51.100.41",
                "source_country": "GB",
                "success": True,
                "user_agent": "Safari/18.0",
            },
            {
                "timestamp": "2026-12-24T14:20:00Z",
                "username": "carol.patel",
                "source_ip": "203.0.113.99",
                "source_country": None,  # unknown country should be skipped safely
                "success": True,
                "user_agent": "Safari/18.0",
            },
            {
                "timestamp": "2026-12-24T14:40:00Z",
                "username": "carol.patel",
                "source_ip": "203.0.113.88",
                "source_country": "JP",
                "success": True,
                "user_agent": "MobileSafari/18.0",
            },
            {
                "timestamp": "2026-12-24T20:00:00Z",
                "username": "carol.patel",
                "source_ip": "198.51.100.41",
                "source_country": "GB",
                "success": True,
                "user_agent": "Safari/18.0",
            },
        ]
    )

    findings = detect_impossible_travel(df, max_travel_window_minutes=60)
    assert len(findings) == 1
    assert findings[0].affected_user_or_ip == "username=carol.patel"
    assert "GB" in findings[0].details and "JP" in findings[0].details
    assert "40m 0s" in findings[0].details

    # Tighter 30-minute threshold should not flag the 40-minute gap.
    assert detect_impossible_travel(df, max_travel_window_minutes=30) == []


def test_ground_truth_all_three_injected_anomalies_caught(tmp_path: Path) -> None:
    sample_path = generate_sample_logs(tmp_path / "sample_logs.csv")
    loaded = load_logs(sample_path)
    df = loaded.df

    findings = run_all_detectors(df)
    assert findings, "Expected all three injected anomalies to be detected"

    # Verify unified sort order: severity (High before Medium), then timestamp ascending.
    sort_keys = [(SEVERITY_ORDER[f.severity], f.primary_timestamp) for f in findings]
    assert sort_keys == sorted(sort_keys)

    # 1. Brute-force burst from 203.0.113.250 (18 failed attempts)
    bf_hits = [
        f
        for f in findings
        if f.rule_name == "brute_force" and f.affected_user_or_ip == "source_ip=203.0.113.250"
    ]
    assert len(bf_hits) == 1
    assert "18 failed login attempts" in bf_hits[0].details

    # 2. Impossible travel for carol.patel (GB -> JP in 28m)
    travel_hits = [
        f
        for f in findings
        if f.rule_name == "impossible_travel"
        and f.affected_user_or_ip == "username=carol.patel"
    ]
    assert len(travel_hits) == 1
    assert "GB" in travel_hits[0].details and "JP" in travel_hits[0].details
    assert travel_hits[0].timestamps[1] == pd.Timestamp("2026-12-24T14:38:00Z")
    assert (travel_hits[0].timestamps[1] - travel_hits[0].timestamps[0]) < pd.Timedelta(hours=1)

    # 3. Off-hours login for david.kim at 2026-12-28 03:17:45 UTC
    off_hours_hits = [
        f
        for f in findings
        if f.rule_name == "off_hours_login"
        and f.affected_user_or_ip == "username=david.kim"
        and f.primary_timestamp == pd.Timestamp("2026-12-28T03:17:45Z")
    ]
    assert len(off_hours_hits) == 1

    # Verify DataFrame conversion preserves required schema.
    findings_df = findings_to_dataframe(findings)
    assert list(findings_df.columns) == [
        "rule_name",
        "severity",
        "affected_user_or_ip",
        "details",
        "timestamp",
        "timestamps",
    ]
    assert len(findings_df) == len(findings)


def test_false_positive_rate_on_baseline_traffic_is_low(tmp_path: Path) -> None:
    sample_path = generate_sample_logs(tmp_path / "sample_logs.csv")
    df = load_logs(sample_path).df
    findings = run_all_detectors(df)
    stats = compute_flag_stats(df, findings)

    # Identify rows belonging purely to normal baseline traffic (excluding the
    # 18 brute-force rows, carol's JP impossible-travel login, and david's 3 AM login).
    injected_indices = set(
        df[
            (df["source_ip"] == "203.0.113.250")
            | ((df["username"] == "carol.patel") & (df["source_country"] == "JP"))
            | ((df["username"] == "david.kim") & (df["timestamp"].dt.hour == 3))
        ].index.tolist()
    )
    # Note: the consecutive GB login immediately before JP (14:17:56 UTC) is paired in impossible travel.
    carol_gb_anchor = {
        idx
        for f in findings
        if f.rule_name == "impossible_travel"
        for idx in f.row_indices
        if idx not in injected_indices
    }
    flagged_indices = {idx for f in findings for idx in f.row_indices}
    normal_flagged = flagged_indices - injected_indices - carol_gb_anchor
    normal_total = len(df) - len(injected_indices) - len(carol_gb_anchor)
    normal_fp_pct = (len(normal_flagged) / normal_total) * 100.0

    # Total flagged rows (including genuine anomalies) should stay small (<10% of 251).
    assert stats["flagged_pct"] < 10.0
    # Pure normal-traffic false positives should be near zero (<2%).
    assert normal_fp_pct < 2.0


def test_empty_dataframe_and_invalid_thresholds() -> None:
    empty = pd.DataFrame(
        columns=["timestamp", "username", "source_ip", "source_country", "success", "user_agent"]
    )
    assert run_all_detectors(empty) == []

    with pytest.raises(ValueError):
        detect_brute_force(empty, threshold=1)
    with pytest.raises(ValueError):
        detect_impossible_travel(empty, max_travel_window_minutes=0)
    with pytest.raises(ValueError):
        detect_off_hours_logins(empty, normal_percentile_range=(90.0, 10.0))
