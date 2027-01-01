"""Unsupervised Isolation Forest anomaly detection layer for LogSentry (Phase 3).

Trains an Isolation Forest on behavioral features from ``features.py``,
converts raw ``decision_function`` values onto an intuitive 0-100 anomaly
score scale (100 = most anomalous in dataset), and applies a configurable
threshold flag.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS, build_features

DEFAULT_SCORE_THRESHOLD = 65.0
DEFAULT_RANDOM_STATE = 42
DEFAULT_N_ESTIMATORS = 200
DEFAULT_CONTAMINATION: str | float = "auto"


@dataclass
class AnomalyModelResult:
    """Output bundle from :func:`score_anomalies`."""

    scores_df: pd.DataFrame
    features_df: pd.DataFrame
    model: IsolationForest | None
    feature_columns: tuple[str, ...]
    score_threshold: float
    summary_stats: dict[str, Any]


def _raw_to_0_100_scores(raw_scores: np.ndarray) -> np.ndarray:
    """Invert Isolation Forest decision_function onto a 0-100 anomaly scale."""
    if len(raw_scores) == 0:
        return np.array([], dtype="float64")
    # Lower decision_function => more anomalous.
    inverted = -raw_scores
    min_val = float(inverted.min())
    max_val = float(inverted.max())
    span = max_val - min_val
    if span <= 1e-12:
        return np.zeros(len(raw_scores), dtype="float64")
    return ((inverted - min_val) / span) * 100.0


def score_anomalies(
    df: pd.DataFrame,
    *,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    contamination: str | float = DEFAULT_CONTAMINATION,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> AnomalyModelResult:
    """Train an Isolation Forest on ``df`` and score every login event.

    Args:
        df: Validated login DataFrame from ``log_loader.load_logs``.
        score_threshold: Events with ``anomaly_score >= score_threshold`` are
            flagged with ``ml_flagged = True``.
        contamination: Passed through to ``IsolationForest``.
        n_estimators: Number of trees in the forest.
        random_state: Random seed for reproducible training and scoring.
    """
    if not (0.0 <= score_threshold <= 105.0):
        raise ValueError("score_threshold must be between 0 and 105")

    features_df = build_features(df)

    base_columns = [
        "timestamp",
        "username",
        "source_ip",
        "source_country",
        "success",
        "raw_score",
        "anomaly_score",
        "ml_rank",
        "ml_flagged",
    ]
    if df.empty:
        empty_scores = pd.DataFrame(columns=base_columns)
        return AnomalyModelResult(
            scores_df=empty_scores,
            features_df=features_df,
            model=None,
            feature_columns=FEATURE_COLUMNS,
            score_threshold=score_threshold,
            summary_stats={
                "total_events": 0,
                "median_score": 0.0,
                "mean_score": 0.0,
                "max_score": 0.0,
                "flagged_count": 0,
                "flagged_pct": 0.0,
            },
        )

    if len(df) < 3:
        raw_scores = np.zeros(len(df), dtype="float64")
        scaled_scores = np.zeros(len(df), dtype="float64")
        model: IsolationForest | None = None
    else:
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(features_df[list(FEATURE_COLUMNS)].to_numpy())
        model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )
        model.fit(x_scaled)
        raw_scores = model.decision_function(x_scaled)
        scaled_scores = _raw_to_0_100_scores(raw_scores)

    scores_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(df["timestamp"], utc=True),
            "username": df["username"].astype(str),
            "source_ip": df["source_ip"].astype(str),
            "source_country": (
                df["source_country"]
                if "source_country" in df.columns
                else pd.Series([None] * len(df), index=df.index)
            ),
            "success": df["success"].astype("bool"),
            "raw_score": np.round(raw_scores, 6),
            "anomaly_score": np.round(scaled_scores, 2),
        },
        index=df.index,
    )
    scores_df["ml_rank"] = (
        scores_df["anomaly_score"].rank(ascending=False, method="min").astype("int64")
    )
    scores_df["ml_flagged"] = scores_df["anomaly_score"] >= score_threshold

    flagged_count = int(scores_df["ml_flagged"].sum())
    summary_stats = {
        "total_events": len(scores_df),
        "median_score": float(scores_df["anomaly_score"].median()),
        "mean_score": float(scores_df["anomaly_score"].mean()),
        "max_score": float(scores_df["anomaly_score"].max()),
        "flagged_count": flagged_count,
        "flagged_pct": (flagged_count / len(scores_df)) * 100.0,
    }

    return AnomalyModelResult(
        scores_df=scores_df,
        features_df=features_df,
        model=model,
        feature_columns=FEATURE_COLUMNS,
        score_threshold=score_threshold,
        summary_stats=summary_stats,
    )
