# LogSentry

LogSentry is a lightweight, local CLI mini-SIEM portfolio and demo project demonstrating end-to-end authentication log ingestion, rule-based anomaly detection, and unsupervised ML scoring. **All data generated and analyzed by this project is strictly synthetic** (all IP addresses come from RFC 5737 documentation/TEST-NET ranges `192.0.2.0/24`, `198.51.100.0/24`, and `203.0.113.0/24`). It has **not** been validated against real production log formats, enterprise authentication systems, or high-volume operational traffic.

## Architecture

LogSentry runs as a three-layer offline Python pipeline with no external APIs or network calls:

```text
generate_sample_logs.py  (synthetic CSV generator, reproducible via seed 42)
          │
          ▼
1. Ingestion & Validation       (log_loader.py)
   - Loads CSV/JSON into a chronologically sorted UTC pandas DataFrame
   - Enforces file-size (50 MiB) and CSV column (128) safety caps
   - Validates timestamp, username, source_ip (IPv4/IPv6), and boolean success
   - Logs and skips malformed rows without crashing
   - Reports clean errors for missing, empty, or malformed files
          │
          ▼
2. Rule-Based Detection         (detectors.py)
   - Brute-force bursts (High): N+ failed logins within a sliding window
   - Off-hours logins (Medium): successful logins outside a user's empirical
     middle 90% UTC hour range (± configurable grace buffer)
   - Impossible travel (High): consecutive known-country changes within a
     configurable time window
          │
          ▼
3. ML Anomaly Scoring & Fusion  (features.py, anomaly_model.py, combined_analysis.py)
   - Engineers 12 numeric behavioral features (cyclical hour/day-of-week,
     weekend flag, rolling 1-hour user/IP attempt & failure counts, new-IP
     and new-country flags, success flag, log1p inter-login gap)
   - Fits StandardScaler + IsolationForest (unsupervised) and maps inverted
     decision_function scores onto a readable 0-100 scale
   - Merges rule findings and ML scores with one row per login event (no
     duplicate rows) and assigns a combined severity label
```

## Synthetic Dataset Design

No real company or customer logs are ever used—avoiding privacy, GDPR/CCPA, and reconnaissance risks while providing reproducible ground-truth patterns for testing.

`sample_logs.csv` is generated automatically by `main.py` when absent (and is intentionally excluded from Git via `.gitignore`). Across 10 days and 8 fictional user profiles, the default dataset includes:

- **Baseline traffic:** Weekday-weighted working hours, consistent home countries/IPs, occasional failures (~5–7%), and ~2% missing optional `source_country` values.
- **Injected anomalies (unlabeled in raw CSV):**
  1. **Brute-force burst:** 18 failed logins from `203.0.113.250` (`RU`) within ~3 minutes targeting `alice.chen` and `bob.martinez`.
  2. **Impossible travel:** `carol.patel` authenticating from `GB` and then `JP` within 1 hour.
  3. **Off-hours login:** `david.kim` (normally 09:00–17:00 UTC) logging in at `03:17:45 UTC`.
- **Ingestion resilience rows:** 3 intentionally malformed rows (invalid timestamp, invalid IPv4, invalid boolean) to demonstrate row-level rejection logging (`--clean` omits them).

## Combined Severity Policy

| Rule Flag | ML Flag | Combined Severity | Confidence |
| --- | --- | --- | --- |
| Yes | Yes | `Critical` | Highest (Rules + ML) |
| Yes | No | Rule severity (`High` / `Medium` / `Low`) | High (Rule Only) |
| No | Yes | `Low` | Lower (ML Only - Worth Review) |
| No | No | `Normal` | None |

## Observed Limitations & Honest Tradeoffs

On the 251 valid events in the default synthetic dataset:
- Deterministic rules catch all 3 injected anomalies with **0.00% false positives** on the 230 normal baseline rows.
- Isolation Forest ranks the brute-force burst at **`#1/251` (100.00)** and impossible travel at **`#2/251` (95.13)**, while the single 3 AM off-hours login scores **58.96 (`#17/251`, 4.5× the 13.13 median)**—just below the default `65.0` threshold, showing why ML complements rather than replaces rules.
- Isolation Forest flags 2 additional Saturday events missed by rules (`frank.okafor` and `henry.novak`). Both come from familiar home IPs, countries, browsers, and normal hours; they are likely **false positives** caused by having only one weekend in a 10-day sample.

## Project Files

| File | Purpose |
| --- | --- |
| `generate_sample_logs.py` | Reproducible synthetic authentication log generator |
| `log_loader.py` | Safe CSV/JSON ingestion, validation, UTC sorting, and quality summary |
| `detectors.py` | Brute-force, off-hours, and impossible-travel rule detectors |
| `features.py` | Behavioral feature engineering for ML |
| `anomaly_model.py` | Unsupervised Isolation Forest scorer (0–100 scale) |
| `combined_analysis.py` | Deduplicated rule + ML fusion and reporting |
| `main.py` | CLI entry point running all three layers end-to-end |
| `test_log_loader.py` | Ingestion, validation, error handling, and adversarial input tests |
| `test_detectors.py` | Rule logic, ground-truth detection, and false-positive tests |
| `test_anomaly_model.py` | Feature, Isolation Forest, threshold, and fusion tests |
| `requirements.txt` | Exact pinned Python dependencies |
| `LICENSE` | MIT License |

## Setup & Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the full pipeline (automatically generates sample_logs.csv if missing)
python3 main.py

# Regenerate clean synthetic data without intentionally malformed rows
python3 main.py --regenerate --clean

# Customize rule and ML thresholds
python3 main.py \
  --brute-force-threshold 5 \
  --brute-force-window 10 \
  --off-hours-buffer 1.0 \
  --travel-window 60 \
  --ml-threshold 65

# Run the full unit test suite
pytest -v
```

## License

Released under the [MIT License](LICENSE).
