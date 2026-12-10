"""Unit tests for Holt-Winters fitting, confidence bands, backtesting, and anomaly severity ranking."""

from __future__ import annotations

import math
import unittest

from hw_anomaly.detector import analyze_network
from hw_anomaly.holtwinters import (
    HoltWintersConfig,
    fit_holtwinters,
    forecast_with_bands,
    rolling_backtest,
    seasonal_naive,
    select_best_model,
    wape,
)
from hw_anomaly.network import INJECTED_ANOMALIES, REGIONS, generate_network


class HoltWintersEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.network = generate_network(seed=2203, total_weeks=156, monitor_weeks=6)
        cls.report = analyze_network(cls.network, seasonal_period=52, holdout_weeks=6, monitor_weeks=6)

    def test_network_generator_dimensions(self) -> None:
        self.assertEqual(len(self.network), 30)
        self.assertTrue(all(len(s.values) == 156 for s in self.network))
        self.assertTrue(all(len(s.weeks) == 156 for s in self.network))

    def test_additive_fit_learns_linear_seasonal_signal(self) -> None:
        m = 12
        series = [
            1000.0 + 15.0 * t + 120.0 * math.sin(2.0 * math.pi * (t % m) / m)
            for t in range(48)
        ]
        cfg = HoltWintersConfig(seasonal_period=m, seasonal_mode="additive", alpha=0.3, beta=0.1, gamma=0.25, phi=1.0)
        fit = fit_holtwinters(series[:36], cfg)
        preds = fit.predict(12)
        err = wape(series[36:], preds)
        self.assertLess(err, 0.025)

    def test_multiplicative_fit_learns_growing_seasonal_signal(self) -> None:
        m = 12
        series = [
            (500.0 + 12.0 * t) * (1.0 + 0.18 * math.sin(2.0 * math.pi * (t % m) / m))
            for t in range(48)
        ]
        cfg = HoltWintersConfig(seasonal_period=m, seasonal_mode="multiplicative", alpha=0.25, beta=0.1, gamma=0.2, phi=0.98)
        fit = fit_holtwinters(series[:36], cfg)
        preds = fit.predict(12)
        naive = seasonal_naive(series[:36], 12, m)
        self.assertLess(wape(series[36:], preds), wape(series[36:], naive))

    def test_damped_trend_grows_slower_than_undamped(self) -> None:
        m = 12
        series = [100.0 + 10.0 * t for t in range(36)]
        damped = fit_holtwinters(
            series, HoltWintersConfig(seasonal_period=m, seasonal_mode="additive", phi=0.85)
        ).predict(12)
        undamped = fit_holtwinters(
            series, HoltWintersConfig(seasonal_period=m, seasonal_mode="additive", phi=1.0)
        ).predict(12)
        self.assertLess(damped[-1], undamped[-1])

    def test_initialization_requires_two_full_cycles(self) -> None:
        with self.assertRaises(ValueError):
            fit_holtwinters([100.0] * 50, HoltWintersConfig(seasonal_period=52))

    def test_seasonal_naive_repeats_last_cycle(self) -> None:
        hist = list(range(1, 13))
        self.assertEqual(seasonal_naive(hist, 6, 12), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    def test_rolling_backtest_returns_residual_count(self) -> None:
        vals = list(self.network[0].values[:150])
        cfg = HoltWintersConfig(seasonal_period=52)
        err, resids = rolling_backtest(vals, cfg, horizon=6, step=6, min_train=126)
        self.assertGreater(err, 0.0)
        self.assertEqual(len(resids), 24)

    def test_confidence_bands_are_strictly_monotonic(self) -> None:
        vals = list(self.network[1].values[:150])
        res = forecast_with_bands(vals, seasonal_period=52, horizon=6)
        for row in res["forecast"]:
            self.assertLessEqual(row["lower_95"], row["lower_80"])
            self.assertLessEqual(row["lower_80"], row["point"])
            self.assertLessEqual(row["point"], row["upper_80"])
            self.assertLessEqual(row["upper_80"], row["upper_95"])

    def test_band_width_expands_with_horizon(self) -> None:
        vals = list(self.network[1].values[:150])
        res = forecast_with_bands(vals, seasonal_period=52, horizon=6)
        w1 = res["forecast"][0]["upper_95"] - res["forecast"][0]["lower_95"]
        w6 = res["forecast"][-1]["upper_95"] - res["forecast"][-1]["lower_95"]
        self.assertGreater(w6, w1)

    def test_holtwinters_beats_seasonal_naive_across_network(self) -> None:
        self.assertLess(self.report.network_hw_holdout_wape, self.report.network_naive_holdout_wape)
        self.assertGreaterEqual(self.report.sites_beating_naive, 27)
        self.assertLess(self.report.network_hw_holdout_wape, 0.03)

    def test_all_injected_anomalies_are_detected(self) -> None:
        alert_map = {a.location_id: a for a in self.report.alerts}
        for loc_id in INJECTED_ANOMALIES:
            self.assertGreater(alert_map[loc_id].breach_weeks, 0)
            self.assertGreater(alert_map[loc_id].severity_score, 0.0)

    def test_persistent_flagship_slippage_ranks_first(self) -> None:
        top = self.report.alerts[0]
        self.assertEqual(top.location_id, "LOC-001")
        self.assertEqual(top.direction, "DOWNSIDE")
        self.assertEqual(top.consecutive_tail_weeks, 5)
        self.assertLess(top.total_dollar_variance, -200000.0)

    def test_structural_anomalies_outrank_single_week_noise(self) -> None:
        ranks = {a.location_id: idx for idx, a in enumerate(self.report.alerts)}
        for structural_id in ("LOC-001", "LOC-019", "LOC-012"):
            self.assertLess(ranks[structural_id], ranks["LOC-030"])

    def test_promo_surge_classified_as_upside(self) -> None:
        alert_map = {a.location_id: a for a in self.report.alerts}
        surge = alert_map["LOC-019"]
        self.assertEqual(surge.direction, "UPSIDE")
        self.assertGreater(surge.total_dollar_variance, 100000.0)

    def test_regional_rollups_reconcile_location_totals(self) -> None:
        self.assertEqual({r["region"] for r in self.report.region_rollups}, set(REGIONS))
        total_locs = sum(r["locations"] for r in self.report.region_rollups)
        self.assertEqual(total_locs, 30)

        # Sum of monitor actuals across regions matches sum across site_details
        reg_actual = sum(r["monitor_actual_total"] for r in self.report.region_rollups)
        site_actual = sum(sum(d["monitor_actual"]) for d in self.report.site_details.values())
        self.assertAlmostEqual(reg_actual, site_actual, places=1)

    def test_select_best_model_returns_valid_wape(self) -> None:
        vals = list(self.network[5].values[:150])
        model, cv_wape, naive_wape, resids = select_best_model(vals, seasonal_period=52, horizon=6)
        self.assertLess(cv_wape, naive_wape)
        self.assertGreater(len(resids), 0)
        self.assertEqual(len(model.predict(6)), 6)


if __name__ == "__main__":
    unittest.main()
