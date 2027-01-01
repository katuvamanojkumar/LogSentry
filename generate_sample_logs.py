"""Synthetic authentication log generator for LogSentry (Phase 1).

Generates realistic fake login events strictly for development, testing, and
future anomaly-detection phases—avoiding any real company or user data.

All IP addresses come from RFC 5737 documentation/TEST-NET blocks:
  - 192.0.2.0/24     (TEST-NET-1)
  - 198.51.100.0/24  (TEST-NET-2)
  - 203.0.113.0/24   (TEST-NET-3)

Deliberately injected anomaly patterns (unlabeled in the output CSV so later
detection phases must discover them organically):
  1. Brute-force burst: 18 consecutive failed logins from 203.0.113.250 within
     ~4 minutes targeting alice.chen and bob.martinez.
  2. Impossible travel: carol.patel logs in successfully from GB and then from
     JP 28 minutes later.
  3. Off-hours login: david.kim (normally strictly 9-to-5) logs in at 03:17 UTC.

By default, 3 intentionally malformed rows are also included to exercise
row-level validation and rejection logging in log_loader.py. Pass --clean to
omit those malformed rows.
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

CSV_FIELDS: tuple[str, ...] = (
    "timestamp",
    "username",
    "source_ip",
    "source_country",
    "success",
    "user_agent",
)

DEFAULT_OUTPUT_PATH = Path("sample_logs.csv")
DEFAULT_SEED = 42


@dataclass(frozen=True)
class UserProfile:
    username: str
    home_country: str
    source_ips: tuple[str, ...]
    work_hour_start: int  # Inclusive UTC hour
    work_hour_end: int    # Exclusive UTC hour
    user_agents: tuple[str, ...]
    failure_rate: float = 0.07


USER_PROFILES: tuple[UserProfile, ...] = (
    UserProfile(
        username="alice.chen",
        home_country="US",
        source_ips=("192.0.2.11", "192.0.2.12"),
        work_hour_start=9,
        work_hour_end=18,
        user_agents=(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36",
            "LogSentry-SSO-Client/2.4 (macOS 15.1)",
        ),
    ),
    UserProfile(
        username="bob.martinez",
        home_country="US",
        source_ips=("192.0.2.21", "192.0.2.22"),
        work_hour_start=8,
        work_hour_end=17,
        user_agents=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/129.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:131.0) Gecko/20100101 Firefox/131.0",
        ),
    ),
    UserProfile(
        username="carol.patel",
        home_country="GB",
        source_ips=("198.51.100.41", "198.51.100.42"),
        work_hour_start=9,
        work_hour_end=17,
        user_agents=(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) AppleWebKit/605.1.15 Version/18.0 Safari/605.1.15",
        ),
    ),
    UserProfile(
        username="david.kim",
        home_country="CA",
        source_ips=("198.51.100.51", "198.51.100.52"),
        work_hour_start=9,
        work_hour_end=17,
        user_agents=(
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36",
            "OpenSSH_9.7p1",
        ),
        failure_rate=0.05,
    ),
    UserProfile(
        username="emma.wilson",
        home_country="DE",
        source_ips=("198.51.100.61", "198.51.100.62"),
        work_hour_start=8,
        work_hour_end=16,
        user_agents=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Edg/129.0.0.0",
        ),
    ),
    UserProfile(
        username="frank.okafor",
        home_country="GB",
        source_ips=("198.51.100.71",),
        work_hour_start=9,
        work_hour_end=18,
        user_agents=(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/129.0.0.0 Safari/537.36",
        ),
    ),
    UserProfile(
        username="grace.liu",
        home_country="SG",
        source_ips=("203.0.113.31", "203.0.113.32"),
        work_hour_start=9,
        work_hour_end=18,
        user_agents=(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/537.36 Chrome/129.0.0.0 Safari/537.36",
            "curl/8.7.1",
        ),
    ),
    UserProfile(
        username="henry.novak",
        home_country="FR",
        source_ips=("203.0.113.41", "203.0.113.42"),
        work_hour_start=8,
        work_hour_end=17,
        user_agents=(
            "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:130.0) Gecko/20100101 Firefox/130.0",
        ),
    ),
)


def _format_ts(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_normal_events(
    rng: random.Random,
    start_date: datetime,
    num_days: int,
) -> list[dict[str, str]]:
    """Generate baseline weekday-focused login traffic for all profiles."""
    events: list[dict[str, str]] = []
    for day_offset in range(num_days):
        current_day = start_date + timedelta(days=day_offset)
        is_weekend = current_day.weekday() >= 5

        for profile in USER_PROFILES:
            # Skip most weekend logins to keep patterns realistic.
            if is_weekend and rng.random() > 0.2:
                continue

            sessions = rng.randint(1, 2) if is_weekend else rng.randint(2, 5)
            for _ in range(sessions):
                hour = rng.randint(profile.work_hour_start, profile.work_hour_end - 1)
                minute = rng.randint(0, 59)
                second = rng.randint(0, 59)
                event_ts = current_day.replace(
                    hour=hour, minute=minute, second=second, microsecond=0
                )
                success = rng.random() >= profile.failure_rate
                # Simulate occasional missing optional field on a small subset of normal logs.
                source_country = "" if rng.random() < 0.02 else profile.home_country
                user_agent = rng.choice(profile.user_agents)
                events.append(
                    {
                        "timestamp": _format_ts(event_ts),
                        "username": profile.username,
                        "source_ip": rng.choice(profile.source_ips),
                        "source_country": source_country,
                        "success": "true" if success else "false",
                        "user_agent": user_agent,
                    }
                )
    return events


def _build_brute_force_anomaly(rng: random.Random) -> list[dict[str, str]]:
    """Inject a rapid burst of 18 failed logins from a single external IP."""
    burst_start = datetime(2026, 12, 23, 21, 14, 0, tzinfo=timezone.utc)
    attacker_ip = "203.0.113.250"
    attacker_country = "RU"
    attacker_ua = "python-requests/2.32.3"
    events: list[dict[str, str]] = []

    current = burst_start
    for i in range(18):
        target = "alice.chen" if i < 14 else "bob.martinez"
        events.append(
            {
                "timestamp": _format_ts(current),
                "username": target,
                "source_ip": attacker_ip,
                "source_country": attacker_country,
                "success": "false",
                "user_agent": attacker_ua,
            }
        )
        current += timedelta(seconds=rng.randint(5, 16))
    return events


def _build_impossible_travel_anomaly() -> list[dict[str, str]]:
    """Inject two successful logins for carol.patel from GB and JP 28 minutes apart."""
    return [
        {
            "timestamp": "2026-12-24T14:10:00Z",
            "username": "carol.patel",
            "source_ip": "198.51.100.41",
            "source_country": "GB",
            "success": "true",
            "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) AppleWebKit/605.1.15 Version/18.0 Safari/605.1.15",
        },
        {
            "timestamp": "2026-12-24T14:38:00Z",
            "username": "carol.patel",
            "source_ip": "203.0.113.88",
            "source_country": "JP",
            "success": "true",
            "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148",
        },
    ]


def _build_off_hours_anomaly() -> list[dict[str, str]]:
    """Inject a 3 AM login for david.kim, who normally logs in 09:00-17:00 UTC."""
    return [
        {
            "timestamp": "2026-12-28T03:17:45Z",
            "username": "david.kim",
            "source_ip": "198.51.100.51",
            "source_country": "CA",
            "success": "true",
            "user_agent": "OpenSSH_9.7p1",
        }
    ]


def _build_malformed_rows() -> list[dict[str, str]]:
    """Create a small set of malformed rows to verify graceful ingestion rejection."""
    return [
        {
            "timestamp": "not-a-valid-timestamp",
            "username": "alice.chen",
            "source_ip": "192.0.2.11",
            "source_country": "US",
            "success": "true",
            "user_agent": "Mozilla/5.0",
        },
        {
            "timestamp": "2026-12-25T10:22:00Z",
            "username": "bob.martinez",
            "source_ip": "999.999.999.999",
            "source_country": "US",
            "success": "false",
            "user_agent": "Mozilla/5.0",
        },
        {
            "timestamp": "2026-12-26T15:04:11Z",
            "username": "emma.wilson",
            "source_ip": "198.51.100.61",
            "source_country": "DE",
            "success": "maybe",
            "user_agent": "Mozilla/5.0",
        },
    ]


def generate_events(
    *,
    seed: int = DEFAULT_SEED,
    start_date: datetime | None = None,
    num_days: int = 10,
    include_malformed: bool = True,
) -> list[dict[str, str]]:
    """Return synthetic login events containing baseline traffic and anomalies."""
    rng = random.Random(seed)
    base_start = start_date or datetime(2026, 12, 21, 0, 0, 0, tzinfo=timezone.utc)

    events = _build_normal_events(rng, base_start, num_days)
    events.extend(_build_brute_force_anomaly(rng))
    events.extend(_build_impossible_travel_anomaly())
    events.extend(_build_off_hours_anomaly())

    if include_malformed:
        events.extend(_build_malformed_rows())

    # Intentionally shuffle so log_loader.py must sort chronologically on load.
    rng.shuffle(events)
    return events


def write_events_csv(events: Sequence[dict[str, str]], output_path: Path) -> Path:
    """Write generated events to a UTF-8 CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(events)
    return output_path


def generate_sample_logs(
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    seed: int = DEFAULT_SEED,
    num_days: int = 10,
    include_malformed: bool = True,
) -> Path:
    """Generate and save synthetic login logs to CSV."""
    destination = Path(output_path)
    events = generate_events(
        seed=seed,
        num_days=num_days,
        include_malformed=include_malformed,
    )
    return write_events_csv(events, destination)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic authentication log data for LogSentry Phase 1."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination CSV path (default: sample_logs.csv).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducible generation (default: 42).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=10,
        help="Number of days of normal baseline traffic to generate (default: 10).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Omit intentionally malformed ingestion-test rows.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    out = generate_sample_logs(
        args.output,
        seed=args.seed,
        num_days=args.days,
        include_malformed=not args.clean,
    )
    print(f"Generated synthetic login dataset at {out}")
