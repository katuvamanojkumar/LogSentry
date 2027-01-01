"""Combined Phase 2 (Rules) + Phase 3 (ML) reporting for LogSentry.

Merges deterministic rule-based findings and unsupervised Isolation Forest
anomaly scores into a single row-aligned table (never duplicating the same
login event) with a transparent combined severity and confidence label.
"""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd

from anomaly_model import AnomalyModelResult
from detectors import AnomalyFinding, SEVERITY_ORDER

COMBINED_SEVERITY_ORDER: dict[str, int] = {
    "Critical": 0,
    "High": 1,
    "Medium": 2,
    "Low": 3,
    "Normal": 4,
}


def _resolve_combined_severity(
    rule_severities: list[str],
    ml_flagged: bool,
) -> tuple[str, str]:
    """Return ``(combined_severity, confidence_label)`` from rule + ML flags."""
    has_rules = bool(rule_severities)
    if has_rules and ml_flagged:
        return "Critical", "Highest (Rules + ML)"
    if has_rules:
        highest_rule = min(rule_severities, key=lambda s: SEVERITY_ORDER.get(s, 99))
        return highest_rule, "High (Rule Only)"
    if ml_flagged:
        return "Low", "Lower (ML Only - Worth Review)"
    return "Normal", "None"


def combine_findings(
    df: pd.DataFrame,
    rule_findings: Sequence[AnomalyFinding],
    ml_result: AnomalyModelResult,
) -> pd.DataFrame:
    """Merge rule findings and ML anomaly scores with exactly one row per event."""
    rule_hits_by_idx: dict[int, list[AnomalyFinding]] = {}
    for finding in rule_findings:
        for idx in finding.row_indices:
            rule_hits_by_idx.setdefault(int(idx), []).append(finding)

    rows: list[dict[str, Any]] = []
    for idx in df.index:
        event_row = df.loc[idx]
        ml_row = ml_result.scores_df.loc[idx]
        hits = rule_hits_by_idx.get(int(idx), [])

        # Deduplicate rule names while keeping deterministic sorted order.
        unique_rules = sorted({h.rule_name for h in hits})
        rule_severities = [h.severity for h in hits]
        highest_rule_sev = (
            min(rule_severities, key=lambda s: SEVERITY_ORDER.get(s, 99))
            if rule_severities
            else "None"
        )
        ml_flagged = bool(ml_row["ml_flagged"])
        combined_severity, confidence = _resolve_combined_severity(
            rule_severities, ml_flagged
        )

        rows.append(
            {
                "event_index": int(idx),
                "timestamp": pd.to_datetime(event_row["timestamp"], utc=True),
                "username": str(event_row["username"]),
                "source_ip": str(event_row["source_ip"]),
                "source_country": (
                    str(event_row["source_country"])
                    if "source_country" in df.columns
                    and pd.notna(event_row["source_country"])
                    else None
                ),
                "success": bool(event_row["success"]),
                "rule_flagged": bool(unique_rules),
                "rule_names": ", ".join(unique_rules) if unique_rules else "",
                "rule_severity": highest_rule_sev,
                "ml_raw_score": float(ml_row["raw_score"]),
                "ml_anomaly_score": float(ml_row["anomaly_score"]),
                "ml_rank": int(ml_row["ml_rank"]),
                "ml_flagged": ml_flagged,
                "combined_severity": combined_severity,
                "confidence": confidence,
            }
        )

    columns = [
        "event_index",
        "timestamp",
        "username",
        "source_ip",
        "source_country",
        "success",
        "rule_flagged",
        "rule_names",
        "rule_severity",
        "ml_raw_score",
        "ml_anomaly_score",
        "ml_rank",
        "ml_flagged",
        "combined_severity",
        "confidence",
    ]
    return pd.DataFrame(rows, columns=columns)


def get_flagged_events(combined_df: pd.DataFrame) -> pd.DataFrame:
    """Return only events flagged by rules and/or ML, sorted by priority."""
    if combined_df.empty:
        return combined_df.copy()
    flagged = combined_df[combined_df["combined_severity"] != "Normal"].copy()
    if flagged.empty:
        return flagged
    flagged["_sev_order"] = flagged["combined_severity"].map(COMBINED_SEVERITY_ORDER)
    flagged = flagged.sort_values(
        by=["_sev_order", "ml_anomaly_score", "timestamp"],
        ascending=[True, False, True],
        kind="mergesort",
    ).drop(columns=["_sev_order"])
    return flagged.reset_index(drop=True)


def get_ml_only_events(combined_df: pd.DataFrame) -> pd.DataFrame:
    """Return events flagged by ML that Phase 2's rules did NOT catch."""
    if combined_df.empty:
        return combined_df.copy()
    ml_only = combined_df[combined_df["ml_flagged"] & (~combined_df["rule_flagged"])].copy()
    if ml_only.empty:
        return ml_only
    return ml_only.sort_values(
        by=["ml_anomaly_score", "timestamp"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def get_ground_truth_ml_rankings(combined_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Summarize where the 3 known injected anomalies rank under the ML model."""
    total = len(combined_df)
    if total == 0:
        return []

    results: list[dict[str, Any]] = []

    bf = combined_df[combined_df["source_ip"] == "203.0.113.250"]
    if not bf.empty:
        top_bf = bf.sort_values("ml_anomaly_score", ascending=False).iloc[0]
        results.append(
            {
                "anomaly": "Brute-force burst (203.0.113.250, 18 events)",
                "best_score": float(top_bf["ml_anomaly_score"]),
                "best_rank": int(top_bf["ml_rank"]),
                "min_score": float(bf["ml_anomaly_score"].min()),
                "median_score": float(bf["ml_anomaly_score"].median()),
                "total_events": total,
                "flagged_count": int(bf["ml_flagged"].sum()),
                "group_size": len(bf),
            }
        )

    travel = combined_df[
        (combined_df["username"] == "carol.patel")
        & (combined_df["source_country"] == "JP")
    ]
    if not travel.empty:
        row = travel.sort_values("ml_anomaly_score", ascending=False).iloc[0]
        results.append(
            {
                "anomaly": "Impossible travel (carol.patel, JP @ 14:38 UTC)",
                "best_score": float(row["ml_anomaly_score"]),
                "best_rank": int(row["ml_rank"]),
                "min_score": float(row["ml_anomaly_score"]),
                "median_score": float(row["ml_anomaly_score"]),
                "total_events": total,
                "flagged_count": int(row["ml_flagged"]),
                "group_size": 1,
            }
        )

    off_hours = combined_df[
        (combined_df["username"] == "david.kim")
        & (combined_df["timestamp"].dt.hour == 3)
    ]
    if not off_hours.empty:
        row = off_hours.sort_values("ml_anomaly_score", ascending=False).iloc[0]
        results.append(
            {
                "anomaly": "Off-hours login (david.kim, 03:17 UTC)",
                "best_score": float(row["ml_anomaly_score"]),
                "best_rank": int(row["ml_rank"]),
                "min_score": float(row["ml_anomaly_score"]),
                "median_score": float(row["ml_anomaly_score"]),
                "total_events": total,
                "flagged_count": int(row["ml_flagged"]),
                "group_size": 1,
            }
        )

    return results


def _fmt_ts(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S UTC")


def format_combined_report(
    combined_df: pd.DataFrame,
    ml_result: AnomalyModelResult,
    *,
    max_flagged_rows: int = 25,
) -> str:
    """Format a readable unified Phase 2 + Phase 3 analysis report."""
    stats = ml_result.summary_stats
    sev_counts = combined_df["combined_severity"].value_counts().to_dict()
    flagged = get_flagged_events(combined_df)
    ml_only = get_ml_only_events(combined_df)
    rankings = get_ground_truth_ml_rankings(combined_df)

    lines = [
        "=== LogSentry Combined Analysis (Rules + Isolation Forest ML) ===",
        f"Total events analyzed  : {stats['total_events']}",
        f"ML score threshold     : {ml_result.score_threshold:.1f} / 100",
        (
            f"ML score distribution  : median={stats['median_score']:.2f}, "
            f"mean={stats['mean_score']:.2f}, max={stats['max_score']:.2f}"
        ),
        f"Events flagged by ML   : {stats['flagged_count']} ({stats['flagged_pct']:.2f}%)",
        (
            "Combined severity      : "
            + ", ".join(
                f"{sev}={sev_counts.get(sev, 0)}"
                for sev in ("Critical", "High", "Medium", "Low", "Normal")
            )
        ),
        f"ML-only (rules missed) : {len(ml_only)}",
    ]

    if rankings:
        lines.append("")
        lines.append("Ground-truth anomalies under Isolation Forest:")
        for item in rankings:
            if item["group_size"] > 1:
                lines.append(
                    f"  - {item['anomaly']}: best={item['best_score']:.2f} "
                    f"(rank #{item['best_rank']}/{item['total_events']}), "
                    f"median={item['median_score']:.2f}, "
                    f"flagged={item['flagged_count']}/{item['group_size']}"
                )
            else:
                status = "FLAGGED" if item["flagged_count"] else "below threshold"
                lines.append(
                    f"  - {item['anomaly']}: score={item['best_score']:.2f} "
                    f"(rank #{item['best_rank']}/{item['total_events']}, {status})"
                )

    if not flagged.empty:
        lines.append("")
        lines.append(
            f"Unified flagged events ({len(flagged)} total, showing up to {max_flagged_rows}):"
        )
        for _, row in flagged.head(max_flagged_rows).iterrows():
            rules = row["rule_names"] if row["rule_names"] else "none"
            country = row["source_country"] if row["source_country"] else "--"
            outcome = "ok" if row["success"] else "fail"
            lines.append(
                f"  - {row['combined_severity'].upper():<8} | ML={row['ml_anomaly_score']:6.2f} "
                f"(#{row['ml_rank']:>3}) | {_fmt_ts(row['timestamp'])} | "
                f"{row['username']:<13} | {row['source_ip']:<14} ({country}) [{outcome:<4}] | "
                f"rules=[{rules}]"
            )
        if len(flagged) > max_flagged_rows:
            lines.append(f"  ... ({len(flagged) - max_flagged_rows} additional flagged events omitted)")

    if not ml_only.empty:
        lines.append("")
        lines.append("Events flagged ONLY by ML (missed by Phase 2 rules):")
        for _, row in ml_only.iterrows():
            country = row["source_country"] if row["source_country"] else "--"
            outcome = "ok" if row["success"] else "fail"
            lines.append(
                f"  - ML={row['ml_anomaly_score']:6.2f} (#{row['ml_rank']:>3}) | "
                f"{_fmt_ts(row['timestamp'])} | {row['username']:<13} | "
                f"{row['source_ip']:<14} ({country}) [{outcome:<4}]"
            )

    lines.append("=================================================================")
    return "\n".join(lines)
