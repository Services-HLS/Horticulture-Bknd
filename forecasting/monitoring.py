"""Forecast performance logging and model metadata persistence."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Store outside forecasting/ so uvicorn --reload does not restart on every forecast log write
_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "forecast"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PERFORMANCE_LOG = _CACHE_DIR / "performance_history.jsonl"
MODEL_REGISTRY = _CACHE_DIR / "model_registry.json"


def log_forecast_run(
    commodity: str,
    state: str,
    model_used: str,
    metrics: dict[str, float],
    *,
    forecast_months: int = 5,
    training_months: int = 0,
    candidates_evaluated: Optional[list[str]] = None,
    walk_forward_folds: int = 0,
    extra: Optional[dict[str, Any]] = None,
) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "commodity": commodity,
        "state": state,
        "model_used": model_used,
        "rmse": metrics.get("rmse", 0.0),
        "mae": metrics.get("mae", 0.0),
        "mape": metrics.get("mape", 0.0),
        "r2": metrics.get("r2", 0.0),
        "forecast_months": forecast_months,
        "training_months": training_months,
        "candidates_evaluated": candidates_evaluated or [],
        "walk_forward_folds": walk_forward_folds,
    }
    if extra:
        record.update(extra)
    try:
        with PERFORMANCE_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("Could not write performance log: %s", exc)


def load_model_registry() -> dict[str, Any]:
    if not MODEL_REGISTRY.exists():
        return {}
    try:
        return json.loads(MODEL_REGISTRY.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_model_registry_entry(
    commodity: str,
    state: str,
    model_name: str,
    metrics: dict[str, float],
    *,
    candidates: Optional[list[str]] = None,
    all_metrics: Optional[dict[str, dict]] = None,
    data_version: Optional[str] = None,
) -> None:
    key = f"{commodity}::{state}"
    registry = load_model_registry()
    registry[key] = {
        "commodity": commodity,
        "state": state,
        "selected_model": model_name,
        "metrics": metrics,
        "candidates_evaluated": candidates or [],
        "all_model_metrics": all_metrics or {},
        "data_version": data_version,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        MODEL_REGISTRY.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not save model registry: %s", exc)
