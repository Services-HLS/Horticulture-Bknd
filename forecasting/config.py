"""Forecasting pipeline configuration."""

from __future__ import annotations

import os

DEFAULT_FORECAST_MONTHS = 5
MIN_DAILY_ROWS = 10
MIN_MONTHLY_ROWS = 8
PREFERRED_HISTORY_MONTHS = 60  # 5 years when available
CONFIDENCE_Z = 1.96

LAG_MONTHS = (1, 2, 3, 6, 12)
ROLL_WINDOWS = (3, 6, 12)

# Factor slider IDs mapped to exogenous feature columns (training hooks for future live feeds)
FACTOR_TO_EXOGENOUS = {
    "rainfall": "rainfall_mm",
    "temperature": "temperature_anomaly",
    "fuel_price": "fuel_price_idx",
    "cpi_inflation": "cpi_food",
    "wpi_veg": "wpi_veg",
    "arrivals": "arrivals_factor_idx",
    "export_policy": "export_policy_idx",
    "festival_demand": "festival_demand_idx",
    "crop_area": "crop_area_pct",
}

EXOGENOUS_FEATURE_COLS = [
    "rainfall_mm",
    "temperature_anomaly",
    "fuel_price_idx",
    "cpi_food",
    "wpi_veg",
    "festival_demand_idx",
    "crop_area_pct",
    "export_policy_idx",
    "procurement_mt",
    "arrivals_factor_idx",
]

SEASON_MAP = {
    6: "kharif", 7: "kharif", 8: "kharif", 9: "kharif", 10: "kharif",
    11: "rabi", 12: "rabi", 1: "rabi", 2: "rabi", 3: "rabi",
    4: "zaid", 5: "zaid",
}

# Indian festival / demand peaks (month → normalized demand index)
FESTIVAL_DEMAND_BY_MONTH = {
    1: 0.55, 2: 0.50, 3: 0.70, 4: 0.45, 5: 0.40,
    6: 0.35, 7: 0.40, 8: 0.45, 9: 0.55, 10: 0.85,
    11: 1.00, 12: 0.90,
}

# Harvest peak months by cropping season
HARVEST_PEAK_MONTHS = {
    "kharif": (9, 10, 11),
    "rabi": (2, 3, 4),
    "zaid": (5, 6),
}

def _is_low_memory() -> bool:
    explicit = os.getenv("LOW_MEMORY", "").lower()
    if explicit in ("0", "false", "no"):
        return False
    if explicit in ("1", "true", "yes"):
        return True
    # Render free/starter instances have 512MB — use lighter models automatically
    return os.getenv("RENDER") == "true"


_LOW_MEMORY = _is_low_memory()

PRIMARY_MODELS = ("random_forest",) if _LOW_MEMORY else ("xgboost", "lightgbm", "random_forest", "catboost")
BENCHMARK_MODELS = ("sarima", "exponential_smoothing") if _LOW_MEMORY else ("prophet", "sarima", "exponential_smoothing")
ALL_MODELS = PRIMARY_MODELS + BENCHMARK_MODELS

# Production forecasts must come from trained ML models (recursive multi-step)
PRODUCTION_MODELS = PRIMARY_MODELS
STATISTICAL_FALLBACK_MODELS = BENCHMARK_MODELS

# Always evaluate ML models; statistical only if every ML model fails
EVALUATION_MODELS = PRODUCTION_MODELS + STATISTICAL_FALLBACK_MODELS

ML_MODEL_SET = frozenset(PRODUCTION_MODELS)

MODEL_CACHE_TTL_SECONDS = int(os.getenv("FORECAST_CACHE_TTL", "86400"))
FORCE_RETRAIN = os.getenv("FORECAST_RETRAIN", "0").lower() in ("1", "true", "yes")
