"""Unit tests for LogSentry Phase 3 feature engineering, ML model, and fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from anomaly_model import score_anomalies
from combined_analysis import (
    combine_findings,
    get_flagged_events,
    get_ground_truth_ml_rankings,
    get_ml_only_events,
)
from detectors import run_all_detectors
from features import FEATURE_COLUMNS, build_features
from generate_sample_logs import generate_sample_logs
from log_loader import load_logs


def test_build_features_produces_clean_numeric_matrix(tmp_path: Path) -> None:
    sample_path = generate_sample_logs(tmp_path / "sample_logs.csv")
    df = load_logs(sample_path).df

    features = build_features(df)
    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert len(features) == len(df)
    assert features.index.equals(df.index)
    assert not features.isna().any().any()
    assert np.isfinite(features.to_numpy()).all()

    # Cyclical encodings must stay within [-1, 1].
    for col in ("hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos"):
        assert (features[col] >= -1.000001).all()
        assert (features[col] <= 1.000001).all()

    # Carol's JP login must be flagged as both a new IP and new country for her.
    jp_idx = df[
        (df["username"] == "carol.patel") & (df["source_country"] == "JP")
    ].index[0]
    assert features.loc[jp_idx, "is_new_ip_for_user"] == 1.0
    assert features.loc[jp_idx, "is_new_country_for_user"] == 1.0

    # Peak brute-force rolling counts from 203.0.113.250 must reach 18.
    bf_idx = df[df["source_ip"] == "203.0.113.250"].index
    assert features.loc[bf_idx, "ip_attempts_last_1h"].max() == 18.0


def test_isolation_forest_trains_and_scores_known_anomalies_above_median(
    tmp_path: Path,
) -> None:
    sample_path = generate_sample_logs(tmp_path / "sample_logs.csv")
    df = load_logs(sample_path).df

    ml_result = score_anomalies(df)
    scores = ml_result.scores_df
    median_score = ml_result.summary_stats["median_score"]

    assert ml_result.model is not None
    assert len(scores) == len(df)
    assert (scores["anomaly_score"] >= 0.0).all()
    assert (scores["anomaly_score"] <= 100.0).all()

    # All 3 known injected anomalies must score strictly above the dataset median.
    bf_median = float(
        scores[scores["source_ip"] == "203.0.113.250"]["anomaly_score"].median()
    )
    travel_score = float(
        scores[
            (scores["username"] == "carol.patel") & (scores["source_country"] == "JP")
        ]["anomaly_score"].iloc[0]
    )
    off_hours_score = float(
        scores[
            (scores["username"] == "david.kim") & (scores["timestamp"].dt.hour == 3)
        ]["anomaly_score"].iloc[0]
    )

    assert bf_median > median_score
    assert travel_score > median_score
    assert off_hours_score > median_score


def test_configurable_threshold_controls_ml_flagging(tmp_path: Path) -> None:
    sample_path = generate_sample_logs(tmp_path / "sample_logs.csv")
    df = load_logs(sample_path).df

    low_thresh = score_anomalies(df, score_threshold=0.0)
    mid_thresh = score_anomalies(df, score_threshold=50.0)
    high_thresh = score_anomalies(df, score_threshold=95.0)
    impossible_thresh = score_anomalies(df, score_threshold=101.0)

    assert low_thresh.summary_stats["flagged_count"] == len(df)
    assert impossible_thresh.summary_stats["flagged_count"] == 0
    assert (
        low_thresh.summary_stats["flagged_count"]
        >= mid_thresh.summary_stats["flagged_count"]
        >= high_thresh.summary_stats["flagged_count"]
        >= impossible_thresh.summary_stats["flagged_count"]
    )

    with pytest.raises(ValueError):
        score_anomalies(df, score_threshold=-5.0)


def test_combine_findings_merges_without_duplicating_events(tmp_path: Path) -> None:
    sample_path = generate_sample_logs(tmp_path / "sample_logs.csv")
    df = load_logs(sample_path).df

    rule_findings = run_all_detectors(df)
    ml_result = score_anomalies(df)
    combined = combine_findings(df, rule_findings, ml_result)

    # Exact 1-to-1 alignment with input DataFrame — no duplicate event rows even
    # when multiple rules (source_ip and username brute_force) match the same row.
    assert len(combined) == len(df)
    assert combined["event_index"].nunique() == len(df)

    # Alice's brute-force events matched two rules; combined must still list each once.
    alice_bf = combined[
        (combined["source_ip"] == "203.0.113.250")
        & (combined["username"] == "alice.chen")
    ]
    assert len(alice_bf) == 14
    assert all("brute_force" in r for r in alice_bf["rule_names"])

    # Verify combined severity assignment consistency across every row.
    for _, row in combined.iterrows():
        if row["rule_flagged"] and row["ml_flagged"]:
            assert row["combined_severity"] == "Critical"
        elif row["rule_flagged"] and not row["ml_flagged"]:
            assert row["combined_severity"] == row["rule_severity"]
        elif not row["rule_flagged"] and row["ml_flagged"]:
            assert row["combined_severity"] == "Low"
        else:
            assert row["combined_severity"] == "Normal"

    flagged = get_flagged_events(combined)
    ml_only = get_ml_only_events(combined)
    assert len(ml_only) == int((combined["ml_flagged"] & ~combined["rule_flagged"]).sum())
    assert len(flagged) == int((combined["combined_severity"] != "Normal").sum())

    rankings = get_ground_truth_ml_rankings(combined)
    assert len(rankings) == 3


def test_empty_and_tiny_dataframe_handled_gracefully() -> None:
    empty = pd.DataFrame(
        columns=["timestamp", "username", "source_ip", "source_country", "success", "user_agent"]
    )
    empty_res = score_anomalies(empty)
    assert empty_res.scores_df.empty
    assert empty_res.summary_stats["total_events"] == 0

    tiny = pd.DataFrame(
        [
            {
                "timestamp": "2026-12-21T09:00:00Z",
                "username": "alice.chen",
                "source_ip": "192.0.2.11",
                "source_country": "US",
                "success": True,
                "user_agent": "Chrome",
            },
            {
                "timestamp": "2026-12-21T10:00:00Z",
                "username": "alice.chen",
                "source_ip": "192.0.2.11",
                "source_country": "US",
                "success": True,
                "user_agent": "Chrome",
            },
        ]
    )
    tiny_res = score_anomalies(tiny)
    assert len(tiny_res.scores_df) == 2
    assert (tiny_res.scores_df["anomaly_score"] == 0.0).all()
