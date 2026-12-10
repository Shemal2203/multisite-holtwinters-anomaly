"""Generate data-driven SVG chart for multi-site Holt-Winters forecasting and anomaly detection."""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

from hw_anomaly.detector import analyze_network


def generate_forecast_svg(output_path: Path) -> dict:
    report = analyze_network()
    top_alert = report.alerts[0]
    detail = report.site_details[top_alert.location_id]

    hist_actual = detail["history_tail_actual"]
    hist_fitted = detail["history_tail_fitted"]
    mon_actual = detail["monitor_actual"]
    mon_bands = detail["monitor_bands"]
    mon_statuses = detail["monitor_statuses"]

    n_hist = len(hist_actual)
    n_mon = len(mon_actual)
    n_total = n_hist + n_mon

    all_y_vals = (
        list(hist_actual)
        + list(hist_fitted)
        + list(mon_actual)
        + [b["lower_95"] for b in mon_bands]
        + [b["upper_95"] for b in mon_bands]
    )
    y_min = min(all_y_vals) * 0.94
    y_max = max(all_y_vals) * 1.05
    if y_max <= y_min:
        y_max = y_min + 1.0

    # Left panel chart box
    px0, py0, pw, ph = 58, 128, 412, 214

    def sx(idx: int) -> float:
        return px0 + (idx / max(1, n_total - 1)) * pw

    def sy(val: float) -> float:
        return py0 + ph - ((val - y_min) / (y_max - y_min)) * ph

    # Build 95% and 80% band polygons across monitoring window (connect from last history point)
    anchor_x = sx(n_hist - 1)
    anchor_y = sy(hist_actual[-1])
    upper95_pts = [(anchor_x, anchor_y)] + [(sx(n_hist + i), sy(b["upper_95"])) for i, b in enumerate(mon_bands)]
    lower95_pts = [(sx(n_hist + i), sy(b["lower_95"])) for i, b in enumerate(mon_bands)] + [(anchor_x, anchor_y)]
    poly95 = " ".join(f"{x:.1f},{y:.1f}" for x, y in (upper95_pts + list(reversed(lower95_pts[:-1]))))

    upper80_pts = [(anchor_x, anchor_y)] + [(sx(n_hist + i), sy(b["upper_80"])) for i, b in enumerate(mon_bands)]
    lower80_pts = [(sx(n_hist + i), sy(b["lower_80"])) for i, b in enumerate(mon_bands)] + [(anchor_x, anchor_y)]
    poly80 = " ".join(f"{x:.1f},{y:.1f}" for x, y in (upper80_pts + list(reversed(lower80_pts[:-1]))))

    # Polylines
    hist_actual_pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(hist_actual))
    hist_fit_pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(hist_fitted))
    fcst_pts = " ".join(
        [f"{anchor_x:.1f},{sy(hist_fitted[-1]):.1f}"]
        + [f"{sx(n_hist + i):.1f},{sy(b['point']):.1f}" for i, b in enumerate(mon_bands)]
    )
    mon_actual_pts = " ".join(
        [f"{anchor_x:.1f},{anchor_y:.1f}"]
        + [f"{sx(n_hist + i):.1f},{sy(v):.1f}" for i, v in enumerate(mon_actual)]
    )

    split_x = (sx(n_hist - 1) + sx(n_hist)) / 2.0

    lines: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 420" width="920" height="420" role="img" aria-label="Multi-Site Holt-Winters Forecast and Severity-Ranked Anomaly Report">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0B1628"/>',
        '      <stop offset="100%" stop-color="#0D1D35"/>',
        "    </linearGradient>",
        "  </defs>",
        '  <rect x="0" y="0" width="920" height="420" rx="12" fill="url(#bgGrad)" stroke="#1E3454" stroke-width="1.5"/>',
        # Title bar
        '  <rect x="24" y="20" width="4" height="36" rx="2" fill="#E5B45B"/>',
        '  <text x="38" y="36" fill="#F4F7FB" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="17" font-weight="700">Multi-Site Holt-Winters Forecasting &amp; Anomaly Detection</text>',
        f'  <text x="38" y="54" fill="#8FA6C6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="11.5">{report.location_count} locations · {report.weeks_per_site} weeks (m=52) · {report.sites_beating_naive}/{report.location_count} beat Seasonal Naive on clean holdout</text>',
        # Right top pill: WAPE comparison
        '  <rect x="656" y="22" width="240" height="28" rx="14" fill="#10203A" stroke="#38D39F" stroke-width="1"/>',
        f'  <text x="776" y="40" text-anchor="middle" fill="#38D39F" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="11" font-weight="700">Holdout WAPE: {report.network_hw_holdout_wape * 100:.2f}% vs Naive {report.network_naive_holdout_wape * 100:.2f}%</text>',
        # Left panel container
        '  <rect x="24" y="72" width="464" height="310" rx="8" fill="#10203A" stroke="#1D3251" stroke-width="1"/>',
        f'  <text x="40" y="95" fill="#F4F7FB" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="13" font-weight="700">#{1} Alert: {escape(top_alert.location_name)} ({escape(top_alert.region)})</text>',
        f'  <text x="40" y="112" fill="#8FA6C6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="10.5">{top_alert.breach_weeks}/{report.monitor_weeks} wks outside 95% band · {top_alert.total_dollar_variance:+,.0f} variance</text>',
    ]

    # Gridlines and y labels
    for frac in (0.0, 0.33, 0.67, 1.0):
        gy = py0 + ph - frac * ph
        gval = y_min + frac * (y_max - y_min)
        lines.extend([
            f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="#1D3251" stroke-width="1"/>',
            f'  <text x="{px0 - 6}" y="{gy + 3:.1f}" text-anchor="end" fill="#6F86A6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">${gval / 1000:.0f}k</text>',
        ])

    # Monitor start divider
    lines.extend([
        f'  <line x1="{split_x:.1f}" y1="{py0}" x2="{split_x:.1f}" y2="{py0 + ph}" stroke="#E5B45B" stroke-width="1" stroke-dasharray="4,3" opacity="0.7"/>',
        f'  <text x="{split_x - 6:.1f}" y="{py0 + 12}" text-anchor="end" fill="#8FA6C6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">In-sample fit</text>',
        f'  <text x="{split_x + 6:.1f}" y="{py0 + 12}" fill="#E5B45B" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">6-wk monitor</text>',
        # Bands
        f'  <polygon points="{poly95}" fill="#22C1C3" opacity="0.16"/>',
        f'  <polygon points="{poly80}" fill="#22C1C3" opacity="0.24"/>',
        # Lines
        f'  <polyline fill="none" stroke="#4D789C" stroke-width="1.5" stroke-dasharray="3,2" points="{hist_fit_pts}"/>',
        f'  <polyline fill="none" stroke="#22C1C3" stroke-width="2" points="{hist_actual_pts}"/>',
        f'  <polyline fill="none" stroke="#E5B45B" stroke-width="2.2" stroke-dasharray="5,3" points="{fcst_pts}"/>',
        f'  <polyline fill="none" stroke="#F4F7FB" stroke-width="2" points="{mon_actual_pts}"/>',
    ])

    # Breach dots
    for i, (val, st) in enumerate(zip(mon_actual, mon_statuses)):
        cx, cy = sx(n_hist + i), sy(val)
        dot_col = "#F25F5C" if st != "NORMAL" else "#38D39F"
        r = 4.2 if st != "NORMAL" else 3.0
        lines.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{dot_col}" stroke="#0B1628" stroke-width="1.2"/>')

    # Legend under left chart
    lines.extend([
        '  <circle cx="48" cy="364" r="3.5" fill="#22C1C3"/>',
        '  <text x="56" y="367" fill="#A9BCD6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">Actual History</text>',
        '  <line x1="138" y1="364" x2="154" y2="364" stroke="#E5B45B" stroke-width="2" stroke-dasharray="4,2"/>',
        '  <text x="160" y="367" fill="#A9BCD6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">HW Forecast &amp; 95% Band</text>',
        '  <circle cx="288" cy="364" r="3.5" fill="#F25F5C"/>',
        '  <text x="296" y="367" fill="#A9BCD6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">95% Band Breach</text>',
    ])

    # Right panel: Severity-Ranked Anomaly Leaderboard + Regional Variance
    lines.extend([
        '  <rect x="502" y="72" width="394" height="310" rx="8" fill="#10203A" stroke="#1D3251" stroke-width="1"/>',
        '  <text x="518" y="95" fill="#F4F7FB" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="13" font-weight="700">Severity-Ranked Anomaly Queue (Top 5)</text>',
        '  <text x="518" y="112" fill="#8FA6C6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="10.5">Score = |z| × streak multiplier × log1p(|$ variance|)</text>',
    ])

    top_alerts = report.alerts[:5]
    max_sev = max((a.severity_score for a in top_alerts), default=1.0)
    for idx, alert in enumerate(top_alerts):
        y = 126 + idx * 36
        bar_w = max(14, round(158 * (alert.severity_score / max_sev)))
        col = "#F25F5C" if alert.direction == "DOWNSIDE" else "#38D39F"
        var_str = f"${alert.total_dollar_variance / 1000:+.0f}k"
        lines.extend([
            f'  <rect x="518" y="{y}" width="362" height="30" rx="5" fill="#0B1628"/>',
            f'  <text x="526" y="{y + 13}" fill="#F4F7FB" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="11" font-weight="600">#{idx + 1} {escape(alert.location_name)}</text>',
            f'  <text x="526" y="{y + 25}" fill="#8FA6C6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">{escape(alert.region)} · {alert.breach_weeks}/{report.monitor_weeks} wks · {escape(var_str)}</text>',
            f'  <rect x="668" y="{y + 9}" width="158" height="10" rx="3" fill="#132542"/>',
            f'  <rect x="668" y="{y + 9}" width="{bar_w}" height="10" rx="3" fill="{col}"/>',
            f'  <text x="872" y="{y + 18}" text-anchor="end" fill="#E5B45B" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="11" font-weight="700">{alert.severity_score:.1f}</text>',
        ])

    # Regional rollup strip inside bottom of right panel
    lines.extend([
        '  <line x1="518" y1="312" x2="880" y2="312" stroke="#1D3251" stroke-width="1"/>',
        '  <text x="518" y="330" fill="#F4F7FB" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="11" font-weight="700">6-Week Regional Monitor Net Variance</text>',
    ])
    for idx, reg in enumerate(report.region_rollups):
        rx = 518 + idx * 92
        rcol = "#F25F5C" if reg["net_variance_dollars"] < 0 else "#38D39F"
        lines.extend([
            f'  <text x="{rx}" y="350" fill="#8FA6C6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="10">{escape(reg["region"])}</text>',
            f'  <text x="{rx}" y="366" fill="{rcol}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700">{reg["net_variance_dollars"] / 1000:+.0f}k</text>',
        ])

    # Footer
    lines.extend([
        '  <text x="24" y="403" fill="#6F86A6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="10">Pure Python 3.12 Triple Exponential Smoothing · Expanding-Window CV · Seed 2203 · Shemal Dave, PhD, PMP</text>',
        '  <text x="896" y="403" text-anchor="end" fill="#E5B45B" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="10" font-weight="600">dr-danalytics.com/platform</text>',
        "</svg>",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report.to_dict()


if __name__ == "__main__":
    out_file = Path(__file__).resolve().parents[1] / "assets" / "forecast_anomaly_report.svg"
    summary = generate_forecast_svg(out_file)
    summary["alerts"] = summary["alerts"][:5]
    print(json.dumps(summary, indent=2))
