"""Behavioral feature engineering for LogSentry Phase 3 (ML anomaly layer).

Transforms the validated, chronologically sorted UTC login DataFrame from
``log_loader.load_logs`` into a purely numeric feature matrix suitable for
unsupervised anomaly detection with scikit-learn.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "user_attempts_last_1h",
    "ip_attempts_last_1h",
    "user_failures_last_1h",
    "is_new_ip_for_user",
    "is_new_country_for_user",
    "is_success",
    "log_minutes_since_prev_user_login",
)


def _compute_rolling_1h_features(
    df: pd.DataFrame,
) -> tuple[list[float], list[float], list[float]]:
    """Count trailing 1-hour attempts/failures per user and source IP."""
    one_hour = pd.Timedelta(hours=1)
    user_windows: dict[str, deque[tuple[pd.Timestamp, bool]]] = {}
    ip_windows: dict[str, deque[pd.Timestamp]] = {}

    user_attempts: list[float] = []
    ip_attempts: list[float] = []
    user_failures: list[float] = []

    for _, row in df.iterrows():
        ts: pd.Timestamp = row["timestamp"]
        user = str(row["username"])
        ip = str(row["source_ip"])
        success = bool(row["success"])

        uw = user_windows.setdefault(user, deque())
        while uw and (ts - uw[0][0]) > one_hour:
            uw.popleft()
        uw.append((ts, success))

        iw = ip_windows.setdefault(ip, deque())
        while iw and (ts - iw[0]) > one_hour:
            iw.popleft()
        iw.append(ts)

        user_attempts.append(float(len(uw)))
        ip_attempts.append(float(len(iw)))
        user_failures.append(float(sum(1 for _, ok in uw if not ok)))

    return user_attempts, ip_attempts, user_failures


def _compute_novelty_and_gap_features(
    df: pd.DataFrame,
) -> tuple[list[float], list[float], list[float]]:
    """Compute new-IP, new-country, and time-since-previous-login per user."""
    seen_ips: dict[str, set[str]] = {}
    seen_countries: dict[str, set[str]] = {}
    last_ts: dict[str, pd.Timestamp] = {}

    new_ip_flags: list[float] = []
    new_country_flags: list[float] = []
    raw_gaps_minutes: list[float | None] = []

    has_country = "source_country" in df.columns

    for _, row in df.iterrows():
        ts: pd.Timestamp = row["timestamp"]
        user = str(row["username"])
        ip = str(row["source_ip"])

        user_ips = seen_ips.setdefault(user, set())
        if not user_ips:
            # Avoid marking every user's very first observed event as anomalous.
            new_ip_flags.append(0.0)
        else:
            new_ip_flags.append(0.0 if ip in user_ips else 1.0)
        user_ips.add(ip)

        if has_country:
            raw_country = row["source_country"]
            country = (
                str(raw_country).strip().upper()
                if pd.notna(raw_country) and str(raw_country).strip()
                else None
            )
            if country is None:
                new_country_flags.append(0.0)
            else:
                user_countries = seen_countries.setdefault(user, set())
                if not user_countries:
                    new_country_flags.append(0.0)
                else:
                    new_country_flags.append(0.0 if country in user_countries else 1.0)
                user_countries.add(country)
        else:
            new_country_flags.append(0.0)

        prev = last_ts.get(user)
        if prev is None:
            raw_gaps_minutes.append(None)
        else:
            raw_gaps_minutes.append(max(0.0, (ts - prev).total_seconds() / 60.0))
        last_ts[user] = ts

    observed_gaps = [g for g in raw_gaps_minutes if g is not None]
    fill_gap = float(np.median(observed_gaps)) if observed_gaps else 0.0
    log_gaps = [
        math.log1p(g if g is not None else fill_gap) for g in raw_gaps_minutes
    ]

    return new_ip_flags, new_country_flags, log_gaps


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build a numeric feature DataFrame aligned to ``df.index``.

    Args:
        df: Validated authentication log DataFrame with ``timestamp``,
            ``username``, ``source_ip``, and ``success`` columns.

    Returns:
        A float64 DataFrame containing ``FEATURE_COLUMNS`` with no NaN values.
    """
    if df.empty:
        return pd.DataFrame(columns=list(FEATURE_COLUMNS), dtype="float64")

    required = {"timestamp", "username", "source_ip", "success"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required column(s): {sorted(missing)}")

    # Compute sequential features in strict chronological order, then re-align
    # to the caller's original index labels.
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work["success"] = work["success"].astype("bool")
    ordered = work.sort_values("timestamp", ascending=True, kind="mergesort")

    hours = (
        ordered["timestamp"].dt.hour
        + ordered["timestamp"].dt.minute / 60.0
        + ordered["timestamp"].dt.second / 3600.0
    ).to_numpy(dtype="float64")
    hour_angle = 2.0 * math.pi * (hours / 24.0)

    dow = ordered["timestamp"].dt.day_of_week.to_numpy(dtype="float64")
    dow_angle = 2.0 * math.pi * (dow / 7.0)
    is_weekend = (dow >= 5).astype("float64")

    user_attempts, ip_attempts, user_failures = _compute_rolling_1h_features(ordered)
    new_ip, new_country, log_gaps = _compute_novelty_and_gap_features(ordered)

    features = pd.DataFrame(
        {
            "hour_sin": np.sin(hour_angle),
            "hour_cos": np.cos(hour_angle),
            "day_of_week_sin": np.sin(dow_angle),
            "day_of_week_cos": np.cos(dow_angle),
            "is_weekend": is_weekend,
            "user_attempts_last_1h": user_attempts,
            "ip_attempts_last_1h": ip_attempts,
            "user_failures_last_1h": user_failures,
            "is_new_ip_for_user": new_ip,
            "is_new_country_for_user": new_country,
            "is_success": ordered["success"].astype("float64").to_numpy(),
            "log_minutes_since_prev_user_login": log_gaps,
        },
        index=ordered.index,
        dtype="float64",
    )

    # Restore caller index order without introducing NaNs.
    return features.loc[df.index]
