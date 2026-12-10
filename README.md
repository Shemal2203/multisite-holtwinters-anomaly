# Multi-Site Holt-Winters Forecasting & Anomaly Engine

[![CI](https://github.com/Shemal2203/multisite-holtwinters-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/Shemal2203/multisite-holtwinters-anomaly/actions/workflows/ci.yml)
[![Live Web Lab](https://img.shields.io/badge/Live%20Web%20Lab-shemal2203.github.io-38D39F?style=flat-square)](https://shemal2203.github.io/multisite-holtwinters-anomaly/)
![Python 3.12](https://img.shields.io/badge/Python-3.12%20Stdlib-306998?style=flat-square&logo=python&logoColor=white)
![Sites 30](https://img.shields.io/badge/Network-30%20Locations%20%C3%97%20156%20Weeks-176A73?style=flat-square)
![License MIT](https://img.shields.io/badge/License-MIT-E5B45B?style=flat-square)

> **Live Interactive Browser Lab:** [**Launch Multi-Site Holt-Winters & Anomaly Command Center →**](https://shemal2203.github.io/multisite-holtwinters-anomaly/) *(30-site forecasting & severity simulator hosted on GitHub Pages)*

> **Operational Principle:** *Leadership shouldn't discover that a location slipped a month after the fact — and operators shouldn't chase single-week low-dollar noise over persistent structural drops.*

Pure-Python 3.12 **Additive & Multiplicative Damped Holt-Winters** engine with expanding-window cross-validation, monotonic 80% / 95% confidence bands, and composite **severity-ranked anomaly rollups** across **Network → Region → Location** levels.

<p align="center">
  <a href="https://shemal2203.github.io/multisite-holtwinters-anomaly/">
    <img src="./assets/forecast_anomaly_report.svg" alt="Multi-Site Holt-Winters Forecast and Anomaly Leaderboard" width="100%" />
  </a>
</p>

## Pipeline Architecture

```mermaid
flowchart LR
    S["30 Site Weekly Series (156 wks, m=52)"] --> CV["Expanding-Window Grid Search (Additive / Multiplicative / Damped phi)"]
    CV -->|"Lowest Validation WAPE"| FIT["Refit Optimal Holt-Winters + Empirical Residual Bands (80% / 95%)"]
    CV --> BASE["Seasonal Naive Comparator (Clean 6-wk Holdout)"]
    FIT --> MON["6-Week Monitoring & Breach Detection"]
    MON --> SEV["Severity Score = |z| × Streak Multiplier × log1p(|$ Variance|)"]
    SEV --> ROLL["Network -> Region -> Location Alert Queue"]
```

## Benchmark Results (30 Locations × 156 Weeks, Seed `2203`)

Generated directly from [`scripts/generate_assets.py`](scripts/generate_assets.py):

- **Network Clean Holdout WAPE:** **1.91%** (Holt-Winters) vs. **9.76%** (Seasonal Naive) — **80.5% error reduction**, **30/30 locations** beating baseline.
- **Severity-Ranked Alert Separation:** Persistent structural shifts (`374.8–509.6`) separate cleanly from transient single-week noise (`36.8`).

| Rank | Location | Region | Direction | Band Breaches | Tail Streak | 6-Wk Breached Variance | Max \|z\| | Severity Score |
| :---: | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: |
| **#1** | **Toronto Harbour** | Ontario | `DOWNSIDE` | 5 / 6 wks | 5 wks | -$303,329.23 | 11.21 | **509.55** |
| **#2** | **Gatineau River** | Quebec | `DOWNSIDE` | 5 / 6 wks | 4 wks | -$81,670.35 | 11.26 | **407.39** |
| **#3** | **Calgary Stampede** | West | `UPSIDE` | 3 / 6 wks | 3 wks | +$154,289.82 | 13.64 | **374.76** |
| #4 | Mississauga Central | Ontario | `UPSIDE` | 2 / 6 wks | 2 wks | +$24,820.01 | 2.78 | 46.39 |
| #5 | Charlottetown Bay | Atlantic | `DOWNSIDE` | 1 / 6 wks | 1 wk | -$7,259.79 | 4.14 | 36.83 |

## Regional 6-Week Monitor Rollup

| Region | Locations | Flagged Sites | Monitor Actual | Monitor Forecast | Net Variance | Max Severity |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| **Ontario** | 8 | 4 | $6,804,910.46 | $7,016,312.13 | -$211,401.67 | 509.55 |
| **Quebec** | 7 | 4 | $5,334,371.24 | $5,410,730.76 | -$76,359.52 | 407.39 |
| **West** | 8 | 5 | $7,168,598.32 | $6,921,331.23 | +$247,267.09 | 374.76 |
| **Atlantic** | 7 | 2 | $3,980,796.84 | $3,958,081.75 | +$22,715.09 | 36.83 |

## Quick Start

```bash
git clone https://github.com/Shemal2203/multisite-holtwinters-anomaly.git
cd multisite-holtwinters-anomaly

# 1. Run all 16 mathematical & anomaly-ranking tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. Emit JSON alert queue & regional rollups
PYTHONPATH=src python3 -m hw_anomaly.detector --top 6

# 3. Regenerate the SVG forecast & severity visual
PYTHONPATH=src python3 scripts/generate_assets.py
```

---
Built by **Dr. Shemal Dave, PhD, PMP** · [Dr.D-Analytics Services](https://dr-danalytics.com/platform)
