"""Model training, walk-forward validation, selection, and caching."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

from forecasting.config import (
    EVALUATION_MODELS,
    FORCE_RETRAIN,
    MIN_MONTHLY_ROWS,
    ML_MODEL_SET,
    MODEL_CACHE_TTL_SECONDS,
    PRODUCTION_MODELS,
    STATISTICAL_FALLBACK_MODELS,
)
from forecasting.features import build_training_set, fit_encoders
from forecasting.forecast_models import (
    compute_metrics,
    create_model,
)
from forecasting.monitoring import save_model_registry_entry

logger = logging.getLogger(__name__)

_PIPELINE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_CACHE_DATA_VERSION: Optional[str] = None


def data_version(price_df: pd.DataFrame) -> str:
    if price_df is None or price_df.empty:
        return "empty"
    return f"{price_df['date'].max()}_{len(price_df)}"


def _walk_forward_years(monthly: pd.DataFrame) -> list[tuple[int, int]]:
    years = sorted(monthly["ds"].dt.year.unique())
    folds: list[tuple[int, int]] = []
    if len(years) >= 3:
        for i in range(len(years) - 1):
            train_end = years[i]
            val_year = years[i + 1]
            if val_year - train_end == 1:
                folds.append((train_end, val_year))
    return folds


def _slice_monthly_by_year(monthly: pd.DataFrame, end_year: int) -> pd.DataFrame:
    return monthly[monthly["ds"].dt.year <= end_year].copy()


def _validation_actuals(monthly: pd.DataFrame, val_year: int) -> pd.DataFrame:
    return monthly[monthly["ds"].dt.year == val_year].copy()


def evaluate_ml_walk_forward(
    model_name: str,
    monthly: pd.DataFrame,
    encoders: dict,
    weekly: Optional[pd.DataFrame],
    folds: list[tuple[int, int]],
) -> dict[str, float]:
    all_true: list[float] = []
    all_pred: list[float] = []

    for train_end, val_year in folds:
        train_monthly = _slice_monthly_by_year(monthly, train_end)
        val_actuals = _validation_actuals(monthly, val_year)
        if len(train_monthly) < MIN_MONTHLY_ROWS or val_actuals.empty:
            continue

        X, y, _, _ = build_training_set(train_monthly, encoders, weekly=weekly)
        if len(y) < 3:
            continue

        try:
            model = create_model(model_name)
            model.fit(train_monthly, X=X, y=y, encoders=encoders, weekly=weekly)
            preds = model.predict(train_monthly, len(val_actuals), weekly=weekly)
            n = min(len(preds), len(val_actuals))
            all_true.extend(val_actuals["y"].values[:n].tolist())
            all_pred.extend(preds["yhat"].values[:n].tolist())
        except Exception as exc:
            logger.debug("Walk-forward failed for %s fold %s: %s", model_name, val_year, exc)

    if not all_true:
        return {"rmse": float("inf"), "mae": float("inf"), "mape": float("inf"), "r2": -1.0}

    return compute_metrics(np.array(all_true), np.array(all_pred))


def evaluate_ts_walk_forward(
    model_name: str,
    monthly: pd.DataFrame,
    folds: list[tuple[int, int]],
) -> dict[str, float]:
    all_true: list[float] = []
    all_pred: list[float] = []

    for train_end, val_year in folds:
        train_monthly = _slice_monthly_by_year(monthly, train_end)
        val_actuals = _validation_actuals(monthly, val_year)
        if len(train_monthly) < MIN_MONTHLY_ROWS or val_actuals.empty:
            continue
        try:
            model = create_model(model_name)
            model.fit(train_monthly)
            preds = model.predict(train_monthly, len(val_actuals))
            n = min(len(preds), len(val_actuals))
            all_true.extend(val_actuals["y"].values[:n].tolist())
            all_pred.extend(preds["yhat"].values[:n].tolist())
        except Exception as exc:
            logger.debug("TS walk-forward failed for %s fold %s: %s", model_name, val_year, exc)

    if not all_true:
        return {"rmse": float("inf"), "mae": float("inf"), "mape": float("inf"), "r2": -1.0}

    return compute_metrics(np.array(all_true), np.array(all_pred))


def _holdout_metrics(
    model_name: str,
    monthly: pd.DataFrame,
    encoders: dict,
    weekly: Optional[pd.DataFrame],
) -> dict[str, float]:
    holdout = min(4, max(2, len(monthly) // 6))
    if len(monthly) <= holdout + 6:
        holdout = max(1, min(2, len(monthly) // 5))

    train_monthly = monthly.iloc[:-holdout].copy()
    val_actuals = monthly.iloc[-holdout:].copy()

    if model_name in ML_MODEL_SET:
        X, y, _, _ = build_training_set(train_monthly, encoders, weekly=weekly)
        if len(y) < 2:
            return {"rmse": float("inf"), "mae": float("inf"), "mape": float("inf"), "r2": -1.0}
        model = create_model(model_name)
        model.fit(train_monthly, X=X, y=y, encoders=encoders, weekly=weekly)
        preds = model.predict(train_monthly, len(val_actuals), weekly=weekly)
    else:
        model = create_model(model_name)
        model.fit(train_monthly)
        preds = model.predict(train_monthly, len(val_actuals))

    n = min(len(preds), len(val_actuals))
    return compute_metrics(val_actuals["y"].values[:n], preds["yhat"].values[:n])


def train_models(
    monthly: pd.DataFrame,
    encoders: dict,
    weekly: Optional[pd.DataFrame],
    candidates: Optional[list[str]] = None,
) -> dict[str, dict[str, float]]:
    """Train and evaluate all candidate models via walk-forward or holdout validation."""
    model_list = candidates or list(EVALUATION_MODELS)
    folds = _walk_forward_years(monthly)
    results: dict[str, dict[str, float]] = {}

    for name in model_list:
        try:
            model = create_model(name)
            if not model.is_available():
                logger.debug("Model %s not available — skipping", name)
                continue
            if folds:
                if name in ML_MODEL_SET:
                    metrics = evaluate_ml_walk_forward(name, monthly, encoders, weekly, folds)
                else:
                    metrics = evaluate_ts_walk_forward(name, monthly, folds)
            else:
                metrics = _holdout_metrics(name, monthly, encoders, weekly)
            if np.isfinite(metrics["rmse"]):
                results[name] = metrics
                logger.info(
                    "Evaluated %s — RMSE=%.2f MAPE=%.2f%% R²=%.3f",
                    name, metrics["rmse"], metrics["mape"], metrics["r2"],
                )
        except Exception as exc:
            logger.warning("Model %s evaluation failed: %s", name, exc)

    return results


def _forecast_variation_ratio(
    model_name: str,
    model: Any,
    monthly: pd.DataFrame,
    weekly: Optional[pd.DataFrame],
    periods: int = 5,
) -> float:
    """Coefficient of variation across multi-step forecast — detects flat dummy-like output."""
    try:
        fc = generate_forecast(model_name, model, monthly, periods, weekly)
        vals = fc["yhat"].astype(float).values
        if len(vals) < 2:
            return 0.0
        mean = float(np.mean(vals))
        if mean <= 0:
            return 0.0
        return float(np.std(vals) / mean)
    except Exception:
        return 0.0


def select_best_model(metrics_by_model: dict[str, dict[str, float]]) -> tuple[str, dict[str, float]]:
    """Prefer trained ML models; statistical models only as last resort."""

    def sort_key(item: tuple[str, dict]) -> tuple:
        name, m = item
        return (m.get("rmse", float("inf")), m.get("mae", float("inf")), -m.get("r2", -1.0))

    if not metrics_by_model:
        return "xgboost", {"rmse": 0.0, "mae": 0.0, "mape": 0.0, "r2": 0.0}

    ml_metrics = {k: v for k, v in metrics_by_model.items() if k in ML_MODEL_SET}
    if ml_metrics:
        return min(ml_metrics.items(), key=sort_key)

    stat_metrics = {
        k: v for k, v in metrics_by_model.items()
        if k in STATISTICAL_FALLBACK_MODELS
    }
    if stat_metrics:
        best_name, best_metrics = min(stat_metrics.items(), key=sort_key)
        logger.warning("All ML models failed validation — falling back to %s", best_name)
        return best_name, best_metrics

    return min(metrics_by_model.items(), key=sort_key)


def _fit_production_model(
    model_name: str,
    monthly: pd.DataFrame,
    encoders: dict,
    weekly: Optional[pd.DataFrame],
) -> Any:
    model = create_model(model_name)
    if model_name in ML_MODEL_SET:
        X, y, _, _ = build_training_set(monthly, encoders, weekly=weekly)
        if len(y) < 2:
            raise ValueError(f"Insufficient training rows ({len(y)}) for {model_name}")
        model.fit(monthly, X=X, y=y, encoders=encoders, weekly=weekly)
        logger.info("Fitted %s on %d feature rows, %d months history", model_name, len(y), len(monthly))
    else:
        model.fit(monthly)
        logger.info("Fitted statistical model %s on %d months", model_name, len(monthly))
    return model


def generate_forecast(
    model_name: str,
    model: Any,
    monthly: pd.DataFrame,
    periods: int,
    weekly: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    if model_name in ML_MODEL_SET:
        return model.predict(monthly, periods, weekly=weekly)
    return model.predict(monthly, periods)


def get_or_train_pipeline(
    price_df: pd.DataFrame,
    commodity: str,
    state: str,
    monthly: pd.DataFrame,
    weekly: pd.DataFrame,
) -> dict[str, Any]:
    """Train all models, select best ML forecaster, cache fitted model."""
    global _CACHE_DATA_VERSION

    dv = f"{data_version(price_df)}_{len(monthly)}"
    if _CACHE_DATA_VERSION != dv:
        _PIPELINE_CACHE.clear()
        _CACHE_DATA_VERSION = dv

    cache_key = (commodity, state)
    cached = _PIPELINE_CACHE.get(cache_key)
    if cached and not FORCE_RETRAIN:
        age = time.time() - cached.get("trained_at", 0)
        if age < MODEL_CACHE_TTL_SECONDS and cached.get("data_version") == dv:
            return cached

    encoders = fit_encoders(price_df)
    folds = _walk_forward_years(monthly)

    # Always run full model tournament — no registry shortcut
    all_metrics = train_models(monthly, encoders, weekly)

    if not any(k in ML_MODEL_SET for k in all_metrics):
        for name in PRODUCTION_MODELS:
            try:
                m = _holdout_metrics(name, monthly, encoders, weekly)
                if np.isfinite(m.get("rmse", float("inf"))):
                    all_metrics[name] = m
            except Exception as exc:
                logger.debug("Relaxed ML eval failed for %s: %s", name, exc)

    ranked = sorted(all_metrics.items(), key=lambda item: (
        item[1].get("rmse", float("inf")),
        item[1].get("mae", float("inf")),
        -item[1].get("r2", -1.0),
    ))
    ml_ranked = [(n, m) for n, m in ranked if n in ML_MODEL_SET]
    stat_ranked = [(n, m) for n, m in ranked if n not in ML_MODEL_SET]

    production_model = None
    best_name = "xgboost"
    best_metrics: dict[str, float] = {}

    for name, metrics in ml_ranked + stat_ranked:
        try:
            candidate = _fit_production_model(name, monthly, encoders, weekly)
            if name in ML_MODEL_SET:
                var_ratio = _forecast_variation_ratio(name, candidate, monthly, weekly)
                if var_ratio < 0.008 and ml_ranked:
                    logger.info(
                        "Skipping %s — flat multi-step forecast (CV=%.4f)",
                        name, var_ratio,
                    )
                    continue
            production_model = candidate
            best_name = name
            best_metrics = metrics
            break
        except Exception as exc:
            logger.warning("Model %s failed to fit: %s", name, exc)

    if production_model is None:
        raise RuntimeError(f"All models failed to fit for {commodity}/{state}")

    is_ml = best_name in ML_MODEL_SET
    artifact = {
        "model_name": best_name,
        "model": production_model,
        "metrics": best_metrics,
        "all_metrics": all_metrics,
        "encoders": encoders,
        "weekly": weekly,
        "folds": len(folds),
        "candidates": list(all_metrics.keys()),
        "trained_at": time.time(),
        "data_version": dv,
        "training_months": len(monthly),
        "forecast_engine": "ml_recursive" if is_ml else "statistical",
    }
    _PIPELINE_CACHE[cache_key] = artifact

    save_model_registry_entry(
        commodity, state, best_name, best_metrics,
        candidates=list(all_metrics.keys()),
        all_metrics=all_metrics,
        data_version=dv,
    )
    logger.info(
        "Selected %s (%s) for %s/%s — RMSE=%.2f MAPE=%.2f%% (%d folds, %d candidates)",
        best_name,
        artifact["forecast_engine"],
        commodity, state,
        best_metrics.get("rmse", 0), best_metrics.get("mape", 0),
        len(folds), len(all_metrics),
    )
    return artifact
