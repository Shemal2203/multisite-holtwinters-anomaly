"""Pure Python 3.12 Holt-Winters triple exponential smoothing and backtesting."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

SeasonalMode = Literal["additive", "multiplicative"]


@dataclass(frozen=True)
class HoltWintersConfig:
    seasonal_period: int = 52
    seasonal_mode: SeasonalMode = "multiplicative"
    alpha: float = 0.25
    beta: float = 0.08
    gamma: float = 0.20
    phi: float = 0.96


@dataclass(frozen=True)
class HoltWintersResult:
    config: HoltWintersConfig
    fitted: list[float]
    residuals: list[float]
    level: float
    trend: float
    seasonals: list[float]
    in_sample_rmse: float
    in_sample_wape: float

    def predict(self, horizon: int) -> list[float]:
        """Generate horizon-step ahead forecasts using stored state."""
        m = self.config.seasonal_period
        preds: list[float] = []
        phi_sum = 0.0
        for h in range(1, horizon + 1):
            phi_sum += self.config.phi ** h
            season_idx = (h - 1) % m
            s_val = self.seasonals[season_idx]
            trend_level = self.level + phi_sum * self.trend
            if self.config.seasonal_mode == "additive":
                val = trend_level + s_val
            else:
                val = trend_level * s_val
            preds.append(max(0.0, val))
        return preds


def wape(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Weighted Absolute Percentage Error."""
    denom = sum(abs(a) for a in actual)
    if denom <= 1e-12:
        return 0.0
    num = sum(abs(a - p) for a, p in zip(actual, predicted))
    return float(num / denom)


def rmse(actual: Sequence[float], predicted: Sequence[float]) -> float:
    if not actual:
        return 0.0
    return math.sqrt(sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual))


def seasonal_naive(history: Sequence[float], horizon: int, seasonal_period: int) -> list[float]:
    """Repeat values from the most recent full seasonal cycle."""
    if len(history) < seasonal_period:
        last = float(history[-1]) if history else 0.0
        return [last] * horizon
    cycle = list(history[-seasonal_period:])
    return [float(cycle[h % seasonal_period]) for h in range(horizon)]


def _initialize_state(
    series: Sequence[float], m: int, mode: SeasonalMode
) -> tuple[float, float, list[float]]:
    """Initialize level, trend, and m seasonal components from the first two full cycles."""
    if len(series) < 2 * m:
        raise ValueError(f"Holt-Winters requires at least 2*m ({2 * m}) periods, got {len(series)}.")

    cycle1 = series[:m]
    cycle2 = series[m : 2 * m]
    mean1 = sum(cycle1) / m
    mean2 = sum(cycle2) / m

    # Classic FPP3 initial trend averaged across paired cycle-to-cycle differences
    trend = sum((cycle2[i] - cycle1[i]) / m for i in range(m)) / m
    half = (m - 1) / 2.0
    level = mean1 - ((m + 1) / 2.0) * trend

    if mode == "additive":
        raw_s = [
            ((cycle1[i] - (mean1 + (i - half) * trend)) + (cycle2[i] - (mean2 + (i - half) * trend))) / 2.0
            for i in range(m)
        ]
        s_shift = sum(raw_s) / m
        seasonals = [s - s_shift for s in raw_s]
    else:
        raw_s = [
            (
                (cycle1[i] / max(mean1 + (i - half) * trend, 1e-6))
                + (cycle2[i] / max(mean2 + (i - half) * trend, 1e-6))
            )
            / 2.0
            for i in range(m)
        ]
        s_scale = sum(raw_s) / m
        seasonals = [max(0.1, s / max(s_scale, 1e-6)) for s in raw_s]
        if level <= 0:
            level = max(mean1, 1e-6)
    return level, trend, seasonals


def fit_holtwinters(series: Sequence[float], config: HoltWintersConfig) -> HoltWintersResult:
    """Fit additive or multiplicative damped Holt-Winters on a univariate series."""
    m = config.seasonal_period
    mode = config.seasonal_mode
    alpha, beta, gamma, phi = config.alpha, config.beta, config.gamma, config.phi

    level, trend, seasonals = _initialize_state(series, m, mode)
    # Keep rolling seasonal buffer of length m
    s_buf = list(seasonals)
    fitted: list[float] = []
    residuals: list[float] = []

    for t, y in enumerate(series):
        s_prev = s_buf[t % m]
        prior_trend_level = level + phi * trend

        if mode == "additive":
            yhat = prior_trend_level + s_prev
            new_level = alpha * (y - s_prev) + (1.0 - alpha) * prior_trend_level
            new_trend = beta * (new_level - level) + (1.0 - beta) * (phi * trend)
            new_season = gamma * (y - prior_trend_level) + (1.0 - gamma) * s_prev
        else:
            yhat = prior_trend_level * s_prev
            safe_s = max(s_prev, 1e-6)
            safe_ptl = max(prior_trend_level, 1e-6)
            new_level = max(1e-6, alpha * (y / safe_s) + (1.0 - alpha) * prior_trend_level)
            new_trend = beta * (new_level - level) + (1.0 - beta) * (phi * trend)
            new_season = max(0.05, gamma * (y / safe_ptl) + (1.0 - gamma) * s_prev)

        fitted.append(max(0.0, yhat))
        residuals.append(y - yhat)
        level = new_level
        trend = new_trend
        s_buf[t % m] = new_season

    # Order seasonals so index 0 aligns with h = 1 (which corresponds to series[T % m])
    n = len(series)
    ordered_seasonals = [s_buf[(n + k) % m] for k in range(m)]
    return HoltWintersResult(
        config=config,
        fitted=fitted,
        residuals=residuals,
        level=level,
        trend=trend,
        seasonals=ordered_seasonals,
        in_sample_rmse=rmse(series, fitted),
        in_sample_wape=wape(series, fitted),
    )


def rolling_backtest(
    series: Sequence[float],
    config: HoltWintersConfig,
    *,
    horizon: int = 6,
    step: int = 6,
    min_train: int | None = None,
) -> tuple[float, list[float]]:
    """Run expanding-window out-of-sample backtesting and return (WAPE, signed_residuals)."""
    m = config.seasonal_period
    start_origin = min_train if min_train is not None else max(2 * m, len(series) - 4 * horizon)
    start_origin = max(2 * m, start_origin)
    if start_origin + horizon > len(series):
        start_origin = len(series) - horizon

    all_actuals: list[float] = []
    all_preds: list[float] = []
    residuals: list[float] = []
    for origin in range(start_origin, len(series) - horizon + 1, step):
        train_slice = series[:origin]
        actual_slice = series[origin : origin + horizon]
        model = fit_holtwinters(train_slice, config)
        preds = model.predict(horizon)
        all_actuals.extend(actual_slice)
        all_preds.extend(preds)
        residuals.extend(a - p for a, p in zip(actual_slice, preds))

    return wape(all_actuals, all_preds), residuals


def select_best_model(
    series: Sequence[float],
    *,
    seasonal_period: int = 52,
    horizon: int = 6,
) -> tuple[HoltWintersResult, float, float, list[float]]:
    """Grid-search mode & smoothing weights via expanding-window CV; return best fit + CV WAPE + naive WAPE."""
    candidates: list[HoltWintersConfig] = []
    for mode in ("multiplicative", "additive"):
        for alpha in (0.18, 0.35):
            for beta in (0.04, 0.12):
                for gamma in (0.12, 0.25):
                    for phi in (0.92, 0.98):
                        candidates.append(
                            HoltWintersConfig(
                                seasonal_period=seasonal_period,
                                seasonal_mode=mode,
                                alpha=alpha,
                                beta=beta,
                                gamma=gamma,
                                phi=phi,
                            )
                        )

    best_cfg = candidates[0]
    best_cv_wape = float("inf")
    best_cv_residuals: list[float] = []

    min_train = max(2 * seasonal_period, len(series) - 4 * horizon)
    for cfg in candidates:
        cv_err, resids = rolling_backtest(series, cfg, horizon=horizon, step=horizon, min_train=min_train)
        if cv_err < best_cv_wape:
            best_cv_wape = cv_err
            best_cfg = cfg
            best_cv_residuals = resids

    # Evaluate Seasonal Naive on identical expanding windows for apples-to-apples comparison
    naive_actuals: list[float] = []
    naive_preds: list[float] = []
    for origin in range(min_train, len(series) - horizon + 1, horizon):
        naive_actuals.extend(series[origin : origin + horizon])
        naive_preds.extend(seasonal_naive(series[:origin], horizon, seasonal_period))
    naive_cv_wape = wape(naive_actuals, naive_preds)

    fitted_model = fit_holtwinters(series, best_cfg)
    return fitted_model, best_cv_wape, naive_cv_wape, best_cv_residuals


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def forecast_with_bands(
    series: Sequence[float],
    *,
    seasonal_period: int = 52,
    horizon: int = 6,
) -> dict:
    """Fit optimal Holt-Winters model and emit forecasts with monotonic 80% and 95% confidence bands."""
    model, cv_wape, naive_wape, cv_resids = select_best_model(
        series, seasonal_period=seasonal_period, horizon=horizon
    )
    point_forecasts = model.predict(horizon)

    # Combine out-of-sample CV residuals with trailing in-sample post-warmup residuals for robust scale
    warmup_resids = model.residuals[2 * seasonal_period :]
    abs_resids = sorted(abs(r) for r in (cv_resids + warmup_resids)) or [0.0]
    sigma = rmse(
        [0.0] * len(cv_resids + warmup_resids),
        cv_resids + warmup_resids,
    )
    # Use conformal quantile blended with normal bands so 80% and 95% never invert
    q80 = max(_quantile(abs_resids, 0.80), 1.2816 * sigma * 0.85)
    q95 = max(_quantile(abs_resids, 0.95), 1.9600 * sigma * 0.90, q80 * 1.15)

    points: list[dict] = []
    for h, pt in enumerate(point_forecasts, start=1):
        # Slight horizon fan expansion (sqrt(1 + 0.08*(h-1))) reflecting multi-step uncertainty
        scale = math.sqrt(1.0 + 0.08 * (h - 1))
        w80 = q80 * scale
        w95 = q95 * scale
        l80 = max(0.0, pt - w80)
        l95 = max(0.0, min(l80, pt - w95))
        u80 = max(pt, pt + w80)
        u95 = max(u80, pt + w95)
        points.append(
            {
                "step": h,
                "point": round(pt, 2),
                "lower_80": round(l80, 2),
                "upper_80": round(u80, 2),
                "lower_95": round(l95, 2),
                "upper_95": round(u95, 2),
                "band_sigma": round(w95 / 1.96, 2) if w95 > 0 else 1.0,
            }
        )

    return {
        "model": model,
        "config": model.config,
        "cv_wape": cv_wape,
        "naive_cv_wape": naive_wape,
        "sigma": sigma,
        "q80": q80,
        "q95": q95,
        "forecast": points,
    }
