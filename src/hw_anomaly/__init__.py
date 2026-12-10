"""Multi-site Holt-Winters forecasting, backtesting, and severity-ranked anomaly detection."""

from __future__ import annotations

__all__ = [
    "AnomalyAlert",
    "HoltWintersConfig",
    "HoltWintersResult",
    "LocationSeries",
    "NetworkReport",
    "analyze_network",
    "fit_holtwinters",
    "forecast_with_bands",
    "generate_network",
    "seasonal_naive",
    "select_best_model",
    "wape",
]


def __getattr__(name: str):
    if name in ("AnomalyAlert", "NetworkReport", "analyze_network"):
        from . import detector

        return getattr(detector, name)
    if name in (
        "HoltWintersConfig",
        "HoltWintersResult",
        "fit_holtwinters",
        "forecast_with_bands",
        "seasonal_naive",
        "select_best_model",
        "wape",
    ):
        from . import holtwinters

        return getattr(holtwinters, name)
    if name in ("LocationSeries", "generate_network"):
        from . import network

        return getattr(network, name)
    raise AttributeError(f"module 'hw_anomaly' has no attribute {name!r}")
