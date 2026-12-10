"""Network-wide Holt-Winters evaluation, anomaly severity scoring, and regional rollups."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math

from .holtwinters import (
    fit_holtwinters,
    forecast_with_bands,
    seasonal_naive,
    select_best_model,
    wape,
)
from .network import LocationSeries, REGIONS, generate_network


@dataclass(frozen=True)
class AnomalyAlert:
    location_id: str
    location_name: str
    region: str
    tier: str
    direction: str  # "DOWNSIDE" | "UPSIDE" | "NORMAL"
    breach_weeks: int
    consecutive_tail_weeks: int
    max_abs_z: float
    total_dollar_variance: float
    latest_actual: float
    latest_forecast: float
    latest_lower_95: float
    latest_upper_95: float
    severity_score: float
    narrative: str


@dataclass(frozen=True)
class NetworkReport:
    location_count: int
    weeks_per_site: int
    holdout_weeks: int
    monitor_weeks: int
    network_hw_holdout_wape: float
    network_naive_holdout_wape: float
    sites_beating_naive: int
    flagged_count: int
    region_rollups: list[dict]
    alerts: list[AnomalyAlert]
    site_details: dict[str, dict]

    def to_dict(self) -> dict:
        return {
            "location_count": self.location_count,
            "weeks_per_site": self.weeks_per_site,
            "holdout_weeks": self.holdout_weeks,
            "monitor_weeks": self.monitor_weeks,
            "network_hw_holdout_wape": round(self.network_hw_holdout_wape, 5),
            "network_naive_holdout_wape": round(self.network_naive_holdout_wape, 5),
            "sites_beating_naive": self.sites_beating_naive,
            "flagged_count": self.flagged_count,
            "region_rollups": self.region_rollups,
            "alerts": [asdict(a) for a in self.alerts],
        }


def _consecutive_tail_breaches(statuses: list[str]) -> int:
    if not statuses or statuses[-1] == "NORMAL":
        return 0
    target = statuses[-1]
    count = 0
    for s in reversed(statuses):
        if s == target:
            count += 1
        else:
            break
    return count


def analyze_network(
    network: list[LocationSeries] | None = None,
    *,
    seasonal_period: int = 52,
    holdout_weeks: int = 6,
    monitor_weeks: int = 6,
) -> NetworkReport:
    """Evaluate all locations: clean out-of-sample backtest + severity-ranked anomaly detection."""
    sites = network if network is not None else generate_network(monitor_weeks=monitor_weeks)

    all_holdout_actual: list[float] = []
    all_hw_holdout_pred: list[float] = []
    all_naive_holdout_pred: list[float] = []
    sites_beating_naive = 0

    alerts: list[AnomalyAlert] = []
    site_details: dict[str, dict] = {}
    region_acc: dict[str, dict] = {
        r: {
            "region": r,
            "locations": 0,
            "flagged_locations": 0,
            "monitor_actual_total": 0.0,
            "monitor_forecast_total": 0.0,
            "net_variance_dollars": 0.0,
            "max_severity": 0.0,
        }
        for r in REGIONS
    }

    for site in sites:
        vals = list(site.values)
        # Split: [0 .. train_end) -> clean holdout [train_end .. monitor_start) -> monitor [monitor_start .. end)
        monitor_start = len(vals) - monitor_weeks
        holdout_start = monitor_start - holdout_weeks

        pre_holdout = vals[:holdout_start]
        holdout_actual = vals[holdout_start:monitor_start]

        # 1. Clean out-of-sample holdout comparison against Seasonal Naive
        hw_pre, _, _, _ = select_best_model(
            pre_holdout, seasonal_period=seasonal_period, horizon=holdout_weeks
        )
        hw_holdout_pred = hw_pre.predict(holdout_weeks)
        naive_holdout_pred = seasonal_naive(pre_holdout, holdout_weeks, seasonal_period)

        site_hw_wape = wape(holdout_actual, hw_holdout_pred)
        site_naive_wape = wape(holdout_actual, naive_holdout_pred)
        if site_hw_wape <= site_naive_wape:
            sites_beating_naive += 1

        all_holdout_actual.extend(holdout_actual)
        all_hw_holdout_pred.extend(hw_holdout_pred)
        all_naive_holdout_pred.extend(naive_holdout_pred)

        # 2. Refit on clean history up to monitor_start and produce 6-week bands
        train_for_monitor = vals[:monitor_start]
        monitor_actual = vals[monitor_start:]
        monitor_week_labels = list(site.weeks[monitor_start:])

        banded = forecast_with_bands(
            train_for_monitor, seasonal_period=seasonal_period, horizon=monitor_weeks
        )
        band_rows = banded["forecast"]

        statuses: list[str] = []
        z_scores: list[float] = []
        variances: list[float] = []
        for actual, f_row in zip(monitor_actual, band_rows):
            pt = f_row["point"]
            diff = actual - pt
            variances.append(diff)
            z = diff / max(f_row["band_sigma"], 1.0)
            z_scores.append(z)
            if actual < f_row["lower_95"]:
                statuses.append("DOWNSIDE")
            elif actual > f_row["upper_95"]:
                statuses.append("UPSIDE")
            else:
                statuses.append("NORMAL")

        breach_indices = [i for i, st in enumerate(statuses) if st != "NORMAL"]
        breach_weeks = len(breach_indices)
        tail_streak = _consecutive_tail_breaches(statuses)

        if breach_weeks > 0:
            # Dominant breach direction & cumulative variance during breached weeks
            dominant_dir = statuses[breach_indices[-1]]
            breach_dollar_var = sum(variances[i] for i in breach_indices)
            max_abs_z = max(abs(z_scores[i]) for i in breach_indices)
            persistence_mult = 1.0 + 0.65 * max(0, tail_streak - 1) + 0.25 * max(0, breach_weeks - tail_streak)
            severity = max_abs_z * persistence_mult * math.log1p(abs(breach_dollar_var))
            narrative = (
                f"{site.location_name} ({site.region}) breached 95% band in {breach_weeks}/{monitor_weeks} wks "
                f"({tail_streak}-wk streak, {dominant_dir.lower()} {breach_dollar_var:+,.0f} variance)."
            )
        else:
            dominant_dir = "NORMAL"
            breach_dollar_var = sum(variances)
            max_abs_z = max(abs(z) for z in z_scores) if z_scores else 0.0
            severity = 0.0
            narrative = f"{site.location_name} tracking within 95% Holt-Winters confidence bands."

        alert = AnomalyAlert(
            location_id=site.location_id,
            location_name=site.location_name,
            region=site.region,
            tier=site.tier,
            direction=dominant_dir,
            breach_weeks=breach_weeks,
            consecutive_tail_weeks=tail_streak,
            max_abs_z=round(max_abs_z, 2),
            total_dollar_variance=round(breach_dollar_var, 2),
            latest_actual=round(monitor_actual[-1], 2),
            latest_forecast=band_rows[-1]["point"],
            latest_lower_95=band_rows[-1]["lower_95"],
            latest_upper_95=band_rows[-1]["upper_95"],
            severity_score=round(severity, 2),
            narrative=narrative,
        )
        alerts.append(alert)

        reg = region_acc[site.region]
        reg["locations"] += 1
        if breach_weeks > 0:
            reg["flagged_locations"] += 1
        reg["monitor_actual_total"] += sum(monitor_actual)
        reg["monitor_forecast_total"] += sum(r["point"] for r in band_rows)
        reg["net_variance_dollars"] += sum(variances)
        reg["max_severity"] = max(reg["max_severity"], severity)

        # Build detailed trace for plotting (last 26 weeks of history + 6-week monitor forecast & bands)
        full_hw_model = banded["model"]
        site_details[site.location_id] = {
            "site": site,
            "holdout_hw_wape": site_hw_wape,
            "holdout_naive_wape": site_naive_wape,
            "config": banded["config"],
            "history_tail_weeks": list(site.weeks[monitor_start - 20 : monitor_start]),
            "history_tail_actual": list(vals[monitor_start - 20 : monitor_start]),
            "history_tail_fitted": [round(x, 2) for x in full_hw_model.fitted[monitor_start - 20 : monitor_start]],
            "monitor_weeks": monitor_week_labels,
            "monitor_actual": monitor_actual,
            "monitor_bands": band_rows,
            "monitor_statuses": statuses,
        }

    alerts.sort(key=lambda a: (a.severity_score, abs(a.total_dollar_variance)), reverse=True)
    flagged_count = sum(1 for a in alerts if a.severity_score > 0)

    rollups = []
    for region in REGIONS:
        rec = region_acc[region]
        rollups.append(
            {
                "region": region,
                "locations": rec["locations"],
                "flagged_locations": rec["flagged_locations"],
                "monitor_actual_total": round(rec["monitor_actual_total"], 2),
                "monitor_forecast_total": round(rec["monitor_forecast_total"], 2),
                "net_variance_dollars": round(rec["net_variance_dollars"], 2),
                "max_severity": round(rec["max_severity"], 2),
            }
        )
    rollups.sort(key=lambda r: r["max_severity"], reverse=True)

    return NetworkReport(
        location_count=len(sites),
        weeks_per_site=len(sites[0].values),
        holdout_weeks=holdout_weeks,
        monitor_weeks=monitor_weeks,
        network_hw_holdout_wape=wape(all_holdout_actual, all_hw_holdout_pred),
        network_naive_holdout_wape=wape(all_holdout_actual, all_naive_holdout_pred),
        sites_beating_naive=sites_beating_naive,
        flagged_count=flagged_count,
        region_rollups=rollups,
        alerts=alerts,
        site_details=site_details,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-site Holt-Winters forecasting & anomaly ranking.")
    parser.add_argument("--top", type=int, default=6, help="Number of top severity alerts to include.")
    args = parser.parse_args()

    report = analyze_network()
    out = report.to_dict()
    out["alerts"] = out["alerts"][: max(1, args.top)]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
