"""
Production-grade monthly horticulture price forecasting engine.

Pipeline:
  forecast_commodity_price()
  ├── prepare_data()
  ├── engineer_features()        (via pipeline / features module)
  ├── train_models()
  ├── evaluate_models()          (walk-forward validation)
  ├── select_best_model()
  ├── generate_forecast()        (recursive for ML models)
  ├── generate_confidence_intervals()
  ├── calculate_statistics()
  └── apply_scenario_to_forecast()  (post-processing — unchanged contract)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from forecasting.config import DEFAULT_FORECAST_MONTHS, MIN_DAILY_ROWS, MIN_MONTHLY_ROWS
from forecasting.data_engineering import display_monthly_slice, prepare_data
from forecasting.forecast_models import generate_confidence_intervals
from forecasting.pipeline import generate_forecast, get_or_train_pipeline
from forecasting.monitoring import log_forecast_run

logger = logging.getLogger(__name__)

# Re-export for backward compatibility
from forecasting.features import build_features, build_training_set, engineer_features  # noqa: F401, E402


def load_and_prepare_data(price_df: pd.DataFrame, commodity: str, state: str) -> pd.DataFrame:
    """Backward-compatible wrapper — returns monthly DataFrame only."""
    monthly, _, _, _ = prepare_data(price_df, commodity, state)
    return monthly


def generate_statistics(
    monthly: pd.DataFrame,
    forecast_df: pd.DataFrame,
    display_monthly: pd.DataFrame,
) -> dict[str, Any]:
    one_yr_ago = monthly["y"].iloc[max(0, len(monthly) - 12):(max(0, len(monthly) - 12) + 3)].mean()
    current_avg = float(display_monthly["y"].tail(3).mean()) if len(display_monthly) > 0 else float(
        monthly["y"].tail(3).mean()
    )
    yoy_change = ((current_avg - one_yr_ago) / one_yr_ago * 100) if one_yr_ago > 0 else 0
    volatility = float(display_monthly["y"].pct_change().std() * 100) if len(display_monthly) > 1 else 0.0

    trend_tail = display_monthly["y"].tail(6) if len(display_monthly) >= 2 else monthly["y"].tail(6)
    if len(trend_tail) >= 2:
        trend_slope = float(np.polyfit(range(len(trend_tail)), trend_tail.values.astype(float), 1)[0])
    else:
        trend_slope = 0.0

    if trend_slope > 50:
        trend = "RISING"
    elif trend_slope < -50:
        trend = "FALLING"
    else:
        trend = "STABLE"

    forecast_3m = float(forecast_df["yhat"].head(3).mean())
    forecast_6m = float(forecast_df["yhat"].head(6).mean())
    expected_change_3m = ((forecast_3m - current_avg) / current_avg * 100) if current_avg > 0 else 0
    expected_change_6m = ((forecast_6m - current_avg) / current_avg * 100) if current_avg > 0 else 0

    return {
        "current_avg_price": round(current_avg, 2),
        "yoy_change_pct": round(float(yoy_change), 2),
        "volatility_pct": round(volatility, 2),
        "trend": trend,
        "forecast_3m_price": round(forecast_3m, 2),
        "forecast_6m_price": round(forecast_6m, 2),
        "expected_change_3m_pct": round(float(expected_change_3m), 2),
        "expected_change_6m_pct": round(float(expected_change_6m), 2),
    }


def forecast_commodity_price(
    price_df: pd.DataFrame,
    commodity: str,
    state: str,
    forecast_months: int = DEFAULT_FORECAST_MONTHS,
    history_period: str = "all",
    model_name: Optional[str] = None,
) -> dict:
    """
    Auto-select the best model per commodity-state via walk-forward validation,
    then generate a recursive multi-step forecast with residual-based confidence bands.
    """
    raw = price_df[
        (price_df["commodity"] == commodity) &
        (price_df["state"] == state)
    ]
    if raw.empty or len(raw) < MIN_DAILY_ROWS:
        return {"error": f"Insufficient data for {commodity} in {state}"}

    monthly, weekly, _seasonal, meta = prepare_data(price_df, commodity, state)
    if len(monthly) < MIN_MONTHLY_ROWS:
        return {"error": "Not enough monthly data points"}

    # Train on full available history (lags need 12+ months); chart shows 1y via history_period
    train_monthly, train_weekly = monthly, weekly
    display_monthly = display_monthly_slice(monthly, history_period)

    try:
        artifact = get_or_train_pipeline(
            price_df, commodity, state, train_monthly, train_weekly,
        )
    except Exception as exc:
        logger.exception("Pipeline training failed for %s/%s: %s", commodity, state, exc)
        return {"error": f"Forecast training failed: {exc}"}

    selected = model_name or artifact["model_name"]
    metrics = artifact["all_metrics"].get(selected, artifact["metrics"])
    production_model = artifact["model"]

    if model_name and model_name != artifact["model_name"]:
        from forecasting.pipeline import _fit_production_model, _holdout_metrics
        production_model = _fit_production_model(model_name, train_monthly, artifact["encoders"], train_weekly)
        selected = model_name
        metrics = _holdout_metrics(model_name, train_monthly, artifact["encoders"], train_weekly)

    forecast_raw = generate_forecast(
        selected,
        production_model,
        train_monthly,
        forecast_months,
        weekly=train_weekly,
    )

    floor = max(float(train_monthly["y"].min()) * 0.05, 1.0)
    forecast_raw = generate_confidence_intervals(forecast_raw, metrics.get("rmse", 0.0), floor=floor)

    stats = generate_statistics(train_monthly, forecast_raw, display_monthly)

    effective_period = history_period if history_period != "all" else "1y"
    last_hist_price = float(display_monthly["y"].iloc[-1]) if not display_monthly.empty else None

    result = {
        "commodity": commodity,
        "state": state,
        "granularity": "monthly",
        "training_period": effective_period,
        "training_months_used": len(train_monthly),
        "display_history_months": len(display_monthly),
        "last_historical_price": round(last_hist_price, 2) if last_hist_price else None,
        "forecast_method": selected,
        "forecast_engine": artifact.get("forecast_engine", "ml_recursive"),
        "model_metrics": metrics,
        "model_selection": {
            "selected_model": selected,
            "forecast_engine": artifact.get("forecast_engine", "ml_recursive"),
            "candidates_evaluated": artifact.get("candidates", []),
            "walk_forward_folds": artifact.get("folds", 0),
            "all_model_metrics": artifact.get("all_metrics", {}),
        },
        **stats,
    }

    log_forecast_run(
        commodity, state, selected, metrics,
        forecast_months=forecast_months,
        training_months=len(train_monthly),
        candidates_evaluated=artifact.get("candidates", []),
        walk_forward_folds=artifact.get("folds", 0),
        extra={"forecast_engine": artifact.get("forecast_engine")},
    )

    result = {
        **result,
        "forecast_points": [
            {
                "date": str(row["ds"].date() if hasattr(row["ds"], "date") else row["ds"]),
                "predicted": round(max(float(row["yhat"]), 1.0), 2),
                "lower": round(max(float(row["yhat_lower"]), 0.0), 2),
                "upper": round(max(float(row["yhat_upper"]), 1.0), 2),
            }
            for _, row in forecast_raw.iterrows()
        ],
        "history_period": history_period,
        "historical_points": [
            {
                "date": str(row["ds"].date() if hasattr(row["ds"], "date") else row["ds"]),
                "price": round(float(row["y"]), 2),
            }
            for _, row in display_monthly.iterrows()
        ],
    }
    return result


# ── Scenario engine (unchanged contract) ──────────────────────────────────────

def apply_scenario_to_forecast(
    forecast_points: list,
    factors: dict,
    sudden_events: list,
    base_price: float,
) -> list:
    """
    Adjust forecast based on 15 macro factors + sudden events.

    factors: {factor_id: slider_value}  where slider_value is -100..+100
             (-100 = maximum negative impact, 0 = neutral, +100 = maximum positive impact on PRICE)
    sudden_events: list of {id, severity, duration_weeks}
    """
    FACTOR_IMPACTS = {
        "rainfall":        (-18, 12),
        "temperature":     (+15, 8),
        "fuel_price":      (+8,  26),
        "cpi_inflation":   (+6,  26),
        "wpi_veg":         (+10, 16),
        "arrivals":        (-20, 4),
        "cold_storage":    (-8,  20),
        "msp_change":      (+7,  26),
        "export_policy":   (-12, 12),
        "festival_demand": (+10, 3),
        "crop_area":       (-15, 20),
        "input_costs":     (+5,  26),
        "labor_wages":     (+4,  26),
        "road_strikes":    (+12, 2),
        "nafed_procure":   (+8,  8),
    }

    SUDDEN_EVENTS = {
        "disease_outbreak": (+35, 6,  "Crop disease reduces supply in affected area"),
        "flood":            (+25, 4,  "Flood damage + road disruption raises prices"),
        "lorry_strike":     (+20, 2,  "Transport blockage causes supply shortage"),
        "drought":          (+30, 16, "Drought reduces crop yield, pushes prices up"),
        "cold_wave":        (+18, 3,  "Cold wave damages standing crops"),
        "heat_wave":        (+15, 3,  "Heat stress accelerates spoilage, crops wilt"),
        "pest_attack":      (+28, 5,  "Pest infestation damages crop, reduces supply"),
        "export_ban":       (-20, 8,  "Sudden export ban creates domestic surplus"),
        "cold_storage_fail":(+15, 3,  "Cold storage failure floods market, then scarcity"),
        "govt_release":     (-18, 4,  "Government releases buffer stock, prices cool"),
    }

    def _weeks_to_months(weeks: int) -> int:
        return max(1, int(round(weeks / 4)))

    total_months = len(forecast_points)
    result = []

    for i, pt in enumerate(forecast_points):
        month_num = i + 1
        multiplier = 1.0

        for fid, slider_val in (factors or {}).items():
            if fid not in FACTOR_IMPACTS or abs(slider_val) < 3:
                continue
            max_impact_pct, decay_weeks = FACTOR_IMPACTS[fid]
            decay_months = min(_weeks_to_months(decay_weeks), total_months)
            factor_pct = (slider_val / 100) * (max_impact_pct / 100)
            if month_num <= decay_months:
                fade = 1.0 - (month_num - 1) / max(decay_months, 1) * 0.25
            else:
                fade = 0.75 * max(0.0, 1.0 - (month_num - decay_months) / max(decay_months, 1))
            multiplier += factor_pct * fade

        for ev in (sudden_events or []):
            eid = ev.get("id", "")
            if eid not in SUDDEN_EVENTS:
                continue
            severity = ev.get("severity", 50) / 100
            start_month = min(_weeks_to_months(ev.get("start_week", 1)), total_months)
            duration_months = min(_weeks_to_months(ev.get("duration_weeks", 2)), total_months)
            impact_pct, natural_decay, _ = SUDDEN_EVENTS[eid]
            actual_decay = min(duration_months, _weeks_to_months(natural_decay))
            months_since_start = month_num - start_month
            if 0 <= months_since_start < actual_decay:
                peak = months_since_start <= 0
                frac = 1.0 if peak else max(0.0, 1.0 - months_since_start / max(actual_decay, 1))
                multiplier += (impact_pct / 100) * severity * frac

        multiplier = float(np.clip(multiplier, 0.55, 1.85))
        adj_predicted = max(pt["predicted"] * multiplier, base_price * 0.1)
        width = pt["upper"] - pt["lower"]
        active_events = len(sudden_events or [])
        active_factors = sum(1 for v in (factors or {}).values() if abs(v) > 5)
        uncertainty = 1.0 + 0.15 * active_factors + 0.25 * active_events
        half_band = (width / 2) * uncertainty

        result.append({
            **pt,
            "adjusted": round(adj_predicted, 2),
            "adj_lower": round(max(adj_predicted - half_band, 0), 2),
            "adj_upper": round(adj_predicted + half_band, 2),
            "multiplier": round(multiplier, 4),
            "delta_pct": round((multiplier - 1) * 100, 2),
        })

    return result


def calculate_profitability(
    price_df: pd.DataFrame,
    production_df: pd.DataFrame,
    commodity: str,
    states: list,
) -> list[dict]:
    """Calculate profitability score for commodity across states."""
    results = []

    PROD_COSTS = {
        "Tomato": 800, "Onion": 700, "Potato": 500, "Brinjal": 600,
        "Cabbage": 400, "Cauliflower": 500, "Capsicum": 1200, "Chilli": 1800,
        "Lady Finger": 900, "Beans": 1100, "Banana": 700, "Mango": 1500,
        "Grapes": 2000, "Pomegranate": 2800, "Guava": 600, "Papaya": 500,
        "Watermelon": 200, "Garlic": 3000, "Ginger": 2500, "Turmeric": 2000,
    }

    prod_cost = PROD_COSTS.get(commodity, 1000)

    for state in states:
        price_data = price_df[
            (price_df["commodity"] == commodity) &
            (price_df["state"] == state)
        ]

        if price_data.empty:
            continue

        avg_price = price_data["modal_price"].mean()
        price_std = price_data["modal_price"].std()

        profit_per_quintal = avg_price - prod_cost
        profit_margin_pct = (profit_per_quintal / avg_price * 100) if avg_price > 0 else 0
        risk_score = (price_std / avg_price * 100) if avg_price > 0 else 50

        score = max(0, min(100, (profit_margin_pct * 0.6) + ((100 - risk_score) * 0.4)))

        results.append({
            "state": state,
            "commodity": commodity,
            "avg_price": round(float(avg_price), 2),
            "prod_cost_estimate": prod_cost,
            "profit_per_quintal": round(float(profit_per_quintal), 2),
            "profit_margin_pct": round(float(profit_margin_pct), 2),
            "price_volatility_pct": round(float(risk_score), 2),
            "profitability_score": round(float(score), 1),
            "recommendation": (
                "HIGHLY PROFITABLE" if score > 65
                else "MODERATELY PROFITABLE" if score > 40
                else "LOW MARGIN - RISKY"
            ),
        })

    results.sort(key=lambda x: x["profitability_score"], reverse=True)
    return results
