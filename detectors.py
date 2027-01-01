"""Rule-based anomaly detection module for LogSentry (Phase 2).

Operates on the validated, chronologically sorted UTC DataFrame produced by
``log_loader.load_logs``. Implements three independent detectors:

  1. Brute-force detection (High): N+ failed login attempts for the same
     source IP or username within a configurable sliding time window.
  2. Off-hours login detection (Medium): logins falling well outside a user's
     empirical normal hour range (middle 90% of successful logins plus a
     configurable grace buffer).
  3. Impossible travel detection (High): consecutive logins for the same user
     from different countries within a configurable travel window.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence

import pandas as pd

SEVERITY_ORDER: dict[str, int] = {
    "High": 0,
    "Medium": 1,
    "Low": 2,
}

# Default configurable thresholds
DEFAULT_BRUTE_FORCE_THRESHOLD = 5
DEFAULT_BRUTE_FORCE_WINDOW_MINUTES = 10
DEFAULT_OFF_HOURS_PERCENTILE_RANGE: tuple[float, float] = (5.0, 95.0)
DEFAULT_OFF_HOURS_BUFFER_HOURS = 1.0
DEFAULT_OFF_HOURS_MIN_BASELINE_LOGINS = 5
DEFAULT_IMPOSSIBLE_TRAVEL_WINDOW_MINUTES = 60


@dataclass(frozen=True)
class AnomalyFinding:
    """Unified representation of a single flagged anomaly across all rules."""

    rule_name: str
    severity: str
    affected_user_or_ip: str
    details: str
    timestamps: tuple[pd.Timestamp, ...]
    row_indices: tuple[int, ...] = ()

    @property
    def primary_timestamp(self) -> pd.Timestamp:
        return self.timestamps[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_name": self.rule_name,
            "severity": self.severity,
            "affected_user_or_ip": self.affected_user_or_ip,
            "details": self.details,
            "timestamp": self.primary_timestamp.isoformat(),
            "timestamps": [ts.isoformat() for ts in self.timestamps],
        }


def _ensure_sorted_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    required = {"timestamp", "username", "source_ip", "success"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required column(s): {sorted(missing)}")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work["success"] = work["success"].astype("bool")
    if not work["timestamp"].is_monotonic_increasing:
        work = work.sort_values("timestamp", ascending=True, kind="mergesort")
    return work


def _format_ts(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S UTC")


def _format_hour(hour_value: float) -> str:
    clamped = max(0.0, min(24.0, hour_value))
    if clamped >= 24.0:
        return "24:00"
    total_minutes = int(round(clamped * 60))
    hours, minutes = divmod(total_minutes, 60)
    if hours >= 24:
        return "24:00"
    return f"{hours:02d}:{minutes:02d}"


def _format_duration(delta: pd.Timedelta) -> str:
    total_seconds = max(0, int(round(delta.total_seconds())))
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes > 0:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def detect_brute_force(
    df: pd.DataFrame,
    *,
    threshold: int = DEFAULT_BRUTE_FORCE_THRESHOLD,
    window_minutes: float = DEFAULT_BRUTE_FORCE_WINDOW_MINUTES,
    group_by: Sequence[str] = ("source_ip", "username"),
) -> list[AnomalyFinding]:
    """Flag bursts of ``threshold``+ failed logins within ``window_minutes``.

    Contiguous/overlapping qualifying windows for the same entity are merged
    into a single finding so one attack burst produces one clear alert instead
    of many duplicate alerts.
    """
    if threshold < 2:
        raise ValueError("threshold must be at least 2")
    if window_minutes <= 0:
        raise ValueError("window_minutes must be positive")

    work = _ensure_sorted_df(df)
    if work.empty:
        return []

    failed = work[~work["success"]]
    if failed.empty:
        return []

    window = pd.Timedelta(minutes=window_minutes)
    findings: list[AnomalyFinding] = []

    for field in group_by:
        if field not in failed.columns:
            continue
        counterpart_field = "username" if field == "source_ip" else "source_ip"

        for entity_value, group in failed.groupby(field, sort=True):
            # Maintain a sliding window over failed events for this entity.
            active: deque[tuple[int, pd.Timestamp, str]] = deque()
            burst_indices: list[int] = []
            burst_timestamps: list[pd.Timestamp] = []
            burst_counterparts: set[str] = set()
            in_burst = False

            def _flush_burst() -> None:
                if not burst_indices:
                    return
                start_ts = burst_timestamps[0]
                end_ts = burst_timestamps[-1]
                duration = end_ts - start_ts
                targets = ", ".join(sorted(burst_counterparts))
                target_label = (
                    "targeted user(s)" if field == "source_ip" else "from source IP(s)"
                )
                details = (
                    f"{len(burst_indices)} failed login attempts within "
                    f"{_format_duration(duration)} "
                    f"({_format_ts(start_ts)} to {_format_ts(end_ts)}; "
                    f"threshold: {threshold} in {window_minutes:g}m) "
                    f"{target_label}: {targets}"
                )
                findings.append(
                    AnomalyFinding(
                        rule_name="brute_force",
                        severity="High",
                        affected_user_or_ip=f"{field}={entity_value}",
                        details=details,
                        timestamps=(start_ts, end_ts),
                        row_indices=tuple(sorted(set(burst_indices))),
                    )
                )

            for idx, row in group.iterrows():
                ts: pd.Timestamp = row["timestamp"]
                other = str(row[counterpart_field])

                while active and (ts - active[0][1]) > window:
                    active.popleft()
                active.append((int(idx), ts, other))

                if len(active) >= threshold:
                    if not in_burst:
                        in_burst = True
                        burst_indices = [item[0] for item in active]
                        burst_timestamps = [item[1] for item in active]
                        burst_counterparts = {item[2] for item in active}
                    else:
                        if int(idx) not in burst_indices:
                            burst_indices.append(int(idx))
                            burst_timestamps.append(ts)
                            burst_counterparts.add(other)
                elif in_burst:
                    # Only close the burst once the new event is outside the window
                    # of the burst's most recent failed attempt.
                    if (ts - burst_timestamps[-1]) > window:
                        _flush_burst()
                        in_burst = False
                        burst_indices = []
                        burst_timestamps = []
                        burst_counterparts = set()

            if in_burst:
                _flush_burst()

    findings.sort(key=lambda item: (SEVERITY_ORDER[item.severity], item.primary_timestamp))
    return findings


def detect_off_hours_logins(
    df: pd.DataFrame,
    *,
    normal_percentile_range: tuple[float, float] = DEFAULT_OFF_HOURS_PERCENTILE_RANGE,
    buffer_hours: float = DEFAULT_OFF_HOURS_BUFFER_HOURS,
    min_baseline_logins: int = DEFAULT_OFF_HOURS_MIN_BASELINE_LOGINS,
    successful_only: bool = True,
) -> list[AnomalyFinding]:
    """Flag logins occurring well outside each user's normal UTC hour range.

    For each user with at least ``min_baseline_logins`` successful logins, the
    core normal range is defined by ``normal_percentile_range`` (default:
    middle 90%, i.e., 5th to 95th percentile). Logins falling outside that core
    range expanded by ``buffer_hours`` on each side are flagged.
    """
    low_pct, high_pct = normal_percentile_range
    if not (0.0 <= low_pct < high_pct <= 100.0):
        raise ValueError("normal_percentile_range must satisfy 0 <= low < high <= 100")
    if buffer_hours < 0:
        raise ValueError("buffer_hours cannot be negative")
    if min_baseline_logins < 2:
        raise ValueError("min_baseline_logins must be at least 2")

    work = _ensure_sorted_df(df)
    if work.empty:
        return []

    work["hour_of_day"] = (
        work["timestamp"].dt.hour
        + work["timestamp"].dt.minute / 60.0
        + work["timestamp"].dt.second / 3600.0
    )

    findings: list[AnomalyFinding] = []
    for username, user_df in work.groupby("username", sort=True):
        baseline = user_df[user_df["success"]]
        if len(baseline) < min_baseline_logins:
            continue

        core_low = float(baseline["hour_of_day"].quantile(low_pct / 100.0))
        core_high = float(baseline["hour_of_day"].quantile(high_pct / 100.0))
        allowed_low = max(0.0, core_low - buffer_hours)
        allowed_high = min(24.0, core_high + buffer_hours)

        candidates = baseline if successful_only else user_df
        for idx, row in candidates.iterrows():
            hour_val = float(row["hour_of_day"])
            if hour_val < allowed_low or hour_val > allowed_high:
                ts: pd.Timestamp = row["timestamp"]
                outcome = "successful" if bool(row["success"]) else "failed"
                details = (
                    f"{outcome.capitalize()} login at {_format_hour(hour_val)} UTC "
                    f"(from {row['source_ip']}) falls outside normal range "
                    f"{_format_hour(core_low)}-{_format_hour(core_high)} UTC "
                    f"(middle {high_pct - low_pct:g}% of {len(baseline)} successful logins, "
                    f"allowed with ±{buffer_hours:g}h buffer: "
                    f"{_format_hour(allowed_low)}-{_format_hour(allowed_high)} UTC)"
                )
                findings.append(
                    AnomalyFinding(
                        rule_name="off_hours_login",
                        severity="Medium",
                        affected_user_or_ip=f"username={username}",
                        details=details,
                        timestamps=(ts,),
                        row_indices=(int(idx),),
                    )
                )

    findings.sort(key=lambda item: (SEVERITY_ORDER[item.severity], item.primary_timestamp))
    return findings


def _build_ip_country_lookup(df: pd.DataFrame) -> dict[str, str]:
    """Infer fallback country mapping from known source_ip rows in the dataset."""
    if "source_country" not in df.columns:
        return {}
    known = df[df["source_country"].notna() & (df["source_country"].astype(str).str.strip() != "")]
    if known.empty:
        return {}
    # Use the most common non-empty country observed per IP.
    lookup: dict[str, str] = {}
    for ip, grp in known.groupby("source_ip"):
        mode = grp["source_country"].astype(str).str.strip().str.upper().mode()
        if not mode.empty:
            lookup[str(ip)] = str(mode.iloc[0])
    return lookup


def _resolve_country(row: pd.Series, ip_lookup: dict[str, str]) -> str | None:
    if "source_country" in row.index:
        raw = row["source_country"]
        if pd.notna(raw):
            text = str(raw).strip().upper()
            if text:
                return text
    return ip_lookup.get(str(row["source_ip"]))


def detect_impossible_travel(
    df: pd.DataFrame,
    *,
    max_travel_window_minutes: float = DEFAULT_IMPOSSIBLE_TRAVEL_WINDOW_MINUTES,
    successful_only: bool = True,
) -> list[AnomalyFinding]:
    """Flag consecutive user logins from different countries within a short window.

    Uses ``source_country`` when available, falling back to a country observed
    elsewhere in the dataset for the same ``source_ip``. Events whose location
    remains unknown are skipped without raising errors.
    """
    if max_travel_window_minutes <= 0:
        raise ValueError("max_travel_window_minutes must be positive")

    work = _ensure_sorted_df(df)
    if work.empty:
        return []

    ip_lookup = _build_ip_country_lookup(work)
    max_gap = pd.Timedelta(minutes=max_travel_window_minutes)
    subset = work[work["success"]] if successful_only else work

    findings: list[AnomalyFinding] = []
    for username, user_df in subset.groupby("username", sort=True):
        prev_event: tuple[int, pd.Timestamp, str, str] | None = None

        for idx, row in user_df.iterrows():
            country = _resolve_country(row, ip_lookup)
            if country is None:
                continue

            ts: pd.Timestamp = row["timestamp"]
            ip = str(row["source_ip"])

            if prev_event is not None:
                prev_idx, prev_ts, prev_country, prev_ip = prev_event
                gap = ts - prev_ts
                if prev_country != country and pd.Timedelta(0) <= gap <= max_gap:
                    details = (
                        f"Login country changed from {prev_country} ({prev_ip} at "
                        f"{_format_ts(prev_ts)}) to {country} ({ip} at {_format_ts(ts)}) "
                        f"in {_format_duration(gap)} "
                        f"(threshold: {max_travel_window_minutes:g}m)"
                    )
                    findings.append(
                        AnomalyFinding(
                            rule_name="impossible_travel",
                            severity="High",
                            affected_user_or_ip=f"username={username}",
                            details=details,
                            timestamps=(prev_ts, ts),
                            row_indices=(prev_idx, int(idx)),
                        )
                    )

            prev_event = (int(idx), ts, country, ip)

    findings.sort(key=lambda item: (SEVERITY_ORDER[item.severity], item.primary_timestamp))
    return findings


def run_all_detectors(
    df: pd.DataFrame,
    *,
    brute_force_threshold: int = DEFAULT_BRUTE_FORCE_THRESHOLD,
    brute_force_window_minutes: float = DEFAULT_BRUTE_FORCE_WINDOW_MINUTES,
    off_hours_percentile_range: tuple[float, float] = DEFAULT_OFF_HOURS_PERCENTILE_RANGE,
    off_hours_buffer_hours: float = DEFAULT_OFF_HOURS_BUFFER_HOURS,
    off_hours_min_baseline_logins: int = DEFAULT_OFF_HOURS_MIN_BASELINE_LOGINS,
    impossible_travel_window_minutes: float = DEFAULT_IMPOSSIBLE_TRAVEL_WINDOW_MINUTES,
) -> list[AnomalyFinding]:
    """Run all three Phase 2 detectors and return unified sorted findings."""
    findings: list[AnomalyFinding] = []
    findings.extend(
        detect_brute_force(
            df,
            threshold=brute_force_threshold,
            window_minutes=brute_force_window_minutes,
        )
    )
    findings.extend(
        detect_off_hours_logins(
            df,
            normal_percentile_range=off_hours_percentile_range,
            buffer_hours=off_hours_buffer_hours,
            min_baseline_logins=off_hours_min_baseline_logins,
        )
    )
    findings.extend(
        detect_impossible_travel(
            df,
            max_travel_window_minutes=impossible_travel_window_minutes,
        )
    )
    findings.sort(key=lambda item: (SEVERITY_ORDER[item.severity], item.primary_timestamp))
    return findings


def findings_to_dataframe(findings: Sequence[AnomalyFinding]) -> pd.DataFrame:
    """Convert a list of ``AnomalyFinding`` objects into a structured DataFrame."""
    columns = [
        "rule_name",
        "severity",
        "affected_user_or_ip",
        "details",
        "timestamp",
        "timestamps",
    ]
    if not findings:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame([f.to_dict() for f in findings], columns=columns)


def compute_flag_stats(
    df: pd.DataFrame,
    findings: Sequence[AnomalyFinding],
) -> dict[str, Any]:
    """Compute counts and percentages of flagged rows relative to ``df``."""
    total_rows = len(df)
    flagged_indices: set[int] = set()
    by_rule: dict[str, int] = {}
    by_severity: dict[str, int] = {}

    for finding in findings:
        flagged_indices.update(finding.row_indices)
        by_rule[finding.rule_name] = by_rule.get(finding.rule_name, 0) + 1
        by_severity[finding.severity] = by_severity.get(finding.severity, 0) + 1

    flagged_rows = len(flagged_indices)
    flagged_pct = (flagged_rows / total_rows * 100.0) if total_rows > 0 else 0.0

    return {
        "total_rows": total_rows,
        "total_findings": len(findings),
        "flagged_rows": flagged_rows,
        "flagged_pct": flagged_pct,
        "by_rule": by_rule,
        "by_severity": by_severity,
    }


def format_findings_report(
    df: pd.DataFrame,
    findings: Sequence[AnomalyFinding],
) -> str:
    """Format a human-readable Phase 2 anomaly detection summary."""
    stats = compute_flag_stats(df, findings)
    lines = [
        "=== LogSentry Anomaly Detection Summary ===",
        f"Total valid rows analyzed : {stats['total_rows']}",
        f"Total anomaly findings    : {stats['total_findings']}",
        f"Unique rows flagged       : {stats['flagged_rows']} ({stats['flagged_pct']:.2f}%)",
    ]

    if stats["by_severity"]:
        sev_parts = [
            f"{sev}={stats['by_severity'][sev]}"
            for sev in ("High", "Medium", "Low")
            if sev in stats["by_severity"]
        ]
        lines.append(f"By severity               : {', '.join(sev_parts)}")

    if stats["by_rule"]:
        rule_parts = [f"{k}={v}" for k, v in sorted(stats["by_rule"].items())]
        lines.append(f"By rule                   : {', '.join(rule_parts)}")

    if not findings:
        lines.append("Flagged anomalies         : None")
    else:
        lines.append("Flagged anomalies (sorted by severity, then timestamp):")
        for idx, item in enumerate(findings, start=1):
            lines.append(
                f"  [{idx}] {item.severity.upper():<6} | {item.rule_name:<17} | "
                f"{item.affected_user_or_ip} | {_format_ts(item.primary_timestamp)}"
            )
            lines.append(f"      {item.details}")

    lines.append("===========================================")
    return "\n".join(lines)
