"""Deterministic 30-location, 4-region weekly network generator with injected structural anomalies."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math
import random

REGIONS: tuple[str, ...] = ("Ontario", "Quebec", "West", "Atlantic")

SITE_SPECS: tuple[tuple[str, str, str, str, float, float], ...] = (
    # location_id, location_name, region, tier, base_weekly_rev, growth_per_week
    ("LOC-001", "Toronto Harbour", "Ontario", "Flagship", 185000.0, 520.0),
    ("LOC-002", "Mississauga Central", "Ontario", "Flagship", 142000.0, 390.0),
    ("LOC-003", "Ottawa Valley", "Ontario", "Flagship", 128000.0, 340.0),
    ("LOC-004", "Brampton North", "Ontario", "Core", 96000.0, 250.0),
    ("LOC-005", "Hamilton Pier", "Ontario", "Core", 88000.0, 220.0),
    ("LOC-006", "London West", "Ontario", "Core", 82000.0, 195.0),
    ("LOC-007", "Windsor Crossing", "Ontario", "Core", 79000.0, 180.0),
    ("LOC-008", "Kitchener Hub", "Ontario", "Growth", 58000.0, 175.0),
    ("LOC-009", "Montreal Ville", "Quebec", "Flagship", 154000.0, 410.0),
    ("LOC-010", "Laval Metro", "Quebec", "Core", 94000.0, 240.0),
    ("LOC-011", "Quebec City Old", "Quebec", "Flagship", 118000.0, 300.0),
    ("LOC-012", "Gatineau River", "Quebec", "Core", 84000.0, 210.0),
    ("LOC-013", "Sherbrooke East", "Quebec", "Core", 74000.0, 180.0),
    ("LOC-014", "Longueuil South", "Quebec", "Core", 76000.0, 185.0),
    ("LOC-015", "Brossard Plaza", "Quebec", "Growth", 61000.0, 155.0),
    ("LOC-016", "Vancouver Burrard", "West", "Flagship", 162000.0, 445.0),
    ("LOC-017", "Burnaby Station", "West", "Core", 98000.0, 260.0),
    ("LOC-018", "Surrey Central", "West", "Core", 91000.0, 235.0),
    ("LOC-019", "Calgary Stampede", "West", "Flagship", 149000.0, 410.0),
    ("LOC-020", "Edmonton Ice", "West", "Flagship", 136000.0, 365.0),
    ("LOC-021", "Winnipeg Forks", "West", "Core", 86000.0, 215.0),
    ("LOC-022", "Saskatoon River", "West", "Growth", 59000.0, 160.0),
    ("LOC-023", "Victoria Harbour", "West", "Growth", 64000.0, 170.0),
    ("LOC-024", "Halifax Pier", "Atlantic", "Flagship", 112000.0, 285.0),
    ("LOC-025", "Dartmouth Crossing", "Atlantic", "Core", 78000.0, 190.0),
    ("LOC-026", "Moncton Hub", "Atlantic", "Core", 72000.0, 175.0),
    ("LOC-027", "Saint John Port", "Atlantic", "Core", 69000.0, 165.0),
    ("LOC-028", "Fredericton Capital", "Atlantic", "Growth", 54000.0, 145.0),
    ("LOC-029", "St. Johns Harbour", "Atlantic", "Growth", 63000.0, 160.0),
    ("LOC-030", "Charlottetown Bay", "Atlantic", "Growth", 44000.0, 110.0),
)

# Ground-truth anomalies applied inside the final 6-week monitoring window (weeks 150..155)
INJECTED_ANOMALIES: dict[str, dict] = {
    "LOC-001": {
        "kind": "structural_slippage",
        "start_offset": 1,  # weeks 151..155 (5 consecutive weeks)
        "multiplier": 0.76,  # -24%
        "label": "Persistent Flagship Slippage (-24%, 5 wks)",
    },
    "LOC-012": {
        "kind": "structural_slippage",
        "start_offset": 2,  # weeks 152..155 (4 consecutive weeks)
        "multiplier": 0.82,  # -18%
        "label": "Mid-Tier Regional Dip (-18%, 4 wks)",
    },
    "LOC-019": {
        "kind": "promo_surge",
        "start_offset": 3,  # weeks 153..155 (3 consecutive weeks)
        "multiplier": 1.21,  # +21%
        "label": "Campaign Surge (+21%, 3 wks)",
    },
    "LOC-030": {
        "kind": "transient_dip",
        "start_offset": 5,  # final week 155 only (1 week)
        "multiplier": 0.82,  # -18%
        "label": "Single-Week Small-Site Noise (-18%, 1 wk)",
    },
}


@dataclass(frozen=True)
class LocationSeries:
    location_id: str
    location_name: str
    region: str
    tier: str
    weeks: tuple[str, ...]
    values: tuple[float, ...]
    injected_anomaly: dict | None = None


def generate_network(
    *,
    seed: int = 2203,
    total_weeks: int = 156,
    monitor_weeks: int = 6,
) -> list[LocationSeries]:
    """Generate 3 years (156 weeks) of weekly revenue across 30 sites with clean holdout & anomalies."""
    rng = random.Random(seed)
    start_monday = date(2023, 12, 18)
    week_labels = tuple((start_monday + timedelta(days=7 * w)).isoformat() for w in range(total_weeks))
    monitor_start = total_weeks - monitor_weeks

    series_list: list[LocationSeries] = []
    for idx, (loc_id, name, region, tier, base_rev, growth) in enumerate(SITE_SPECS):
        phase = (idx % 4) * 0.15
        vals: list[float] = []
        anomaly = INJECTED_ANOMALIES.get(loc_id)
        for w in range(total_weeks):
            # Annual harmonic + holiday lift around weeks 47-51 & summer peak around weeks 26-34
            annual_angle = 2.0 * math.pi * (w % 52) / 52.0
            season = (
                1.0
                + 0.11 * math.sin(annual_angle - 1.2 + phase)
                + 0.06 * math.cos(2.0 * annual_angle)
            )
            if (w % 52) in (49, 50, 51):
                season += 0.10
            elif (w % 52) in (2, 3, 4):
                season -= 0.07

            expected = (base_rev + growth * w) * season
            noise = rng.gauss(1.0, 0.018)
            val = expected * noise

            if anomaly and w >= monitor_start + anomaly["start_offset"]:
                val *= anomaly["multiplier"]

            vals.append(round(max(1000.0, val), 2))

        series_list.append(
            LocationSeries(
                location_id=loc_id,
                location_name=name,
                region=region,
                tier=tier,
                weeks=week_labels,
                values=tuple(vals),
                injected_anomaly=anomaly,
            )
        )
    return series_list
