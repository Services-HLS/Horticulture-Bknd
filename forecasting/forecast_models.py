"""Forecast model wrappers — ML, statistical, and benchmark models."""

from __future__ import annotations

import logging
import warnings
from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from forecasting.config import CONFIDENCE_Z
from forecasting.features import (
    FEATURE_COLUMNS,
    engineer_features,
    features_to_matrix,
)

logger = logging.getLogger(__name__)


class BaseForecaster(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, monthly: pd.DataFrame, **kwargs: Any) -> None:
        ...

    @abstractmethod
    def predict(self, monthly: pd.DataFrame, periods: int, **kwargs: Any) -> pd.DataFrame:
        ...

    def is_available(self) -> bool:
        return True


class MLForecaster(BaseForecaster):
    """Gradient boosting / ensemble models using engineered features."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._model: Any = None
        self._encoders: dict = {}
        self._weekly: Optional[pd.DataFrame] = None

    def _create_estimator(self) -> Any:
        if self.name == "xgboost":
            from xgboost import XGBRegressor
            return XGBRegressor(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.8,
                reg_alpha=0.2,
                reg_lambda=1.5,
                min_child_weight=2,
                random_state=42,
                n_jobs=-1,
                objective="reg:squarederror",
            )
        if self.name == "lightgbm":
            from lightgbm import LGBMRegressor
            return LGBMRegressor(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.8,
                reg_alpha=0.2,
                reg_lambda=1.5,
                min_child_weight=2,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
        if self.name == "catboost":
            from catboost import CatBoostRegressor
            return CatBoostRegressor(
                iterations=300,
                depth=6,
                learning_rate=0.05,
                l2_leaf_reg=3.0,
                random_seed=42,
                verbose=False,
            )
        if self.name == "random_forest":
            return RandomForestRegressor(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            )
        raise ValueError(f"Unknown ML model: {self.name}")

    def is_available(self) -> bool:
        try:
            self._create_estimator()
            return True
        except ImportError:
            return False

    def fit(
        self,
        monthly: pd.DataFrame,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        encoders: Optional[dict] = None,
        weekly: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> None:
        self._encoders = encoders or {}
        self._weekly = weekly
        if X is None or y is None:
            from forecasting.features import build_training_set
            X, y, _, _ = build_training_set(monthly, self._encoders, weekly=weekly)
        self._model = self._create_estimator()
        self._model.fit(X, y)

    def predict(self, monthly: pd.DataFrame, periods: int, **kwargs: Any) -> pd.DataFrame:
        return recursive_ml_forecast(
            self._model, monthly, self._encoders, periods, weekly=self._weekly
        )


def recursive_ml_forecast(
    model: Any,
    monthly: pd.DataFrame,
    encoders: dict,
    periods: int,
    weekly: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Recursive multi-step forecast — each prediction feeds the next month's lags."""
    extended = monthly.copy()
    last_date = pd.Timestamp(extended["ds"].max())
    future_rows: list[dict[str, Any]] = []

    for step in range(1, periods + 1):
        future_date = last_date + pd.DateOffset(months=step)
        same_month = extended[extended["ds"].dt.month == future_date.month]
        est_arrivals = float(same_month["arrivals"].mean()) if not same_month.empty else float(
            extended["arrivals"].tail(3).mean()
        )

        forecast_stub = pd.Series({
            "ds": future_date,
            "y": np.nan,
            "arrivals": est_arrivals,
            "min_price": np.nan,
            "max_price": np.nan,
            "market_days": float(extended["market_days"].tail(3).mean()),
            "commodity": extended.iloc[0]["commodity"],
            "state": extended.iloc[0]["state"],
            "price_spread": float(extended["price_spread"].tail(3).mean()),
        })
        feats = engineer_features(
            extended, encoders, len(extended) - 1,
            weekly=weekly,
            history_override=extended,
            forecast_row=forecast_stub,
        )
        X = features_to_matrix([feats])
        yhat = float(model.predict(X)[0])
        yhat = max(yhat, 1.0)

        future_rows.append({"ds": future_date, "yhat": yhat})
        extended = pd.concat([
            extended,
            pd.DataFrame([{**forecast_stub.to_dict(), "y": yhat}]),
        ], ignore_index=True)

    return pd.DataFrame(future_rows)


class ProphetForecaster(BaseForecaster):
    name = "prophet"

    def __init__(self) -> None:
        self._train_df: Optional[pd.DataFrame] = None

    def is_available(self) -> bool:
        try:
            import prophet  # noqa: F401
            return True
        except ImportError:
            return False

    def fit(self, monthly: pd.DataFrame, **kwargs: Any) -> None:
        self._train_df = monthly[["ds", "y"]].copy()

    def predict(self, monthly: pd.DataFrame, periods: int, **kwargs: Any) -> pd.DataFrame:
        train = (self._train_df if self._train_df is not None else monthly[["ds", "y"]]).copy()
        try:
            from prophet import Prophet
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cap = float(train["y"].max()) * 2.0
                floor = max(float(train["y"].min()) * 0.4, 1.0)
                train["cap"] = cap
                train["floor"] = floor
                m = Prophet(
                    growth="logistic",
                    yearly_seasonality=True,
                    weekly_seasonality=False,
                    daily_seasonality=False,
                    changepoint_prior_scale=0.03,
                    seasonality_prior_scale=5,
                    seasonality_mode="additive",
                )
                m.fit(train)
                future = m.make_future_dataframe(periods=periods, freq="MS")
                future["cap"] = cap
                future["floor"] = floor
                forecast = m.predict(future)
                result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods).copy()
                min_price = float(train["y"].min())
                max_price = float(train["y"].max())
                recent_avg = float(train["y"].tail(6).mean())
                lo = max(min_price * 0.4, recent_avg * 0.35, 1.0)
                hi = max(max_price * 1.6, recent_avg * 2.2)
                result["yhat"] = result["yhat"].clip(lower=lo, upper=hi)
                result["yhat_lower"] = result["yhat_lower"].clip(lower=max(lo * 0.85, 0))
                result["yhat_upper"] = result["yhat_upper"].clip(lower=lo, upper=hi * 1.15)
                return result.rename(columns={"yhat_lower": "yhat_lower", "yhat_upper": "yhat_upper"})
        except Exception as exc:
            logger.warning("Prophet forecast failed: %s", exc)
            return ExponentialSmoothingForecaster()._predict_from_series(train, periods)


class SARIMAForecaster(BaseForecaster):
    name = "sarima"

    def __init__(self) -> None:
        self._fitted: Any = None
        self._train: Optional[pd.DataFrame] = None

    def is_available(self) -> bool:
        try:
            import statsmodels  # noqa: F401
            return True
        except ImportError:
            return False

    def fit(self, monthly: pd.DataFrame, **kwargs: Any) -> None:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        self._train = monthly[["ds", "y"]].copy()
        y = self._train["y"].astype(float).values
        n = len(y)
        seasonal = 12 if n >= 24 else 0
        order = (1, 1, 1)
        seasonal_order = (1, 0, 1, seasonal) if seasonal else (0, 0, 0, 0)
        try:
            self._fitted = SARIMAX(
                y, order=order, seasonal_order=seasonal_order,
                enforce_stationarity=False, enforce_invertibility=False,
            ).fit(disp=False, maxiter=100)
        except Exception:
            self._fitted = SARIMAX(y, order=(1, 1, 0), seasonal_order=(0, 0, 0, 0)).fit(disp=False)

    def predict(self, monthly: pd.DataFrame, periods: int, **kwargs: Any) -> pd.DataFrame:
        if self._fitted is None:
            self.fit(monthly)
        train_ref = self._train if self._train is not None else monthly
        last_date = pd.Timestamp(train_ref["ds"].max())
        fc = self._fitted.forecast(periods)
        rows = []
        for i, val in enumerate(fc, start=1):
            rows.append({
                "ds": last_date + pd.DateOffset(months=i),
                "yhat": max(float(val), 1.0),
            })
        return pd.DataFrame(rows)


class ExponentialSmoothingForecaster(BaseForecaster):
    name = "exponential_smoothing"

    def __init__(self) -> None:
        self._train: Optional[pd.DataFrame] = None

    def fit(self, monthly: pd.DataFrame, **kwargs: Any) -> None:
        self._train = monthly[["ds", "y"]].copy()

    def predict(self, monthly: pd.DataFrame, periods: int, **kwargs: Any) -> pd.DataFrame:
        train = self._train if self._train is not None else monthly[["ds", "y"]]
        return self._predict_from_series(train, periods)

    def _predict_from_series(self, train: pd.DataFrame, periods: int) -> pd.DataFrame:
        values = train["y"].values.astype(float)
        n = len(values)
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            seasonal = 12 if n >= 24 else None
            model = ExponentialSmoothing(
                values, trend="add", seasonal="add" if seasonal else None, seasonal_periods=seasonal
            ).fit(optimized=True)
            preds = model.forecast(periods)
        except Exception:
            alpha = 0.3
            smoothed = [values[0]]
            for v in values[1:]:
                smoothed.append(alpha * v + (1 - alpha) * smoothed[-1])
            x = np.arange(n)
            slope, intercept = np.polyfit(x, smoothed, 1)
            preds = [max(intercept + slope * (n + i), 1.0) for i in range(1, periods + 1)]

        last_date = pd.Timestamp(train["ds"].max())
        std = float(np.std(values[-12:])) if len(values) >= 12 else float(np.std(values))
        rows = []
        for i, yhat in enumerate(preds, start=1):
            yhat = max(float(yhat), 1.0)
            rows.append({
                "ds": last_date + pd.DateOffset(months=i),
                "yhat": yhat,
                "yhat_lower": max(yhat - CONFIDENCE_Z * std, 0),
                "yhat_upper": yhat + CONFIDENCE_Z * std,
            })
        return pd.DataFrame(rows)


def create_model(name: str) -> BaseForecaster:
    if name in ("xgboost", "lightgbm", "random_forest", "catboost"):
        return MLForecaster(name)
    if name == "prophet":
        return ProphetForecaster()
    if name == "sarima":
        return SARIMAForecaster()
    if name == "exponential_smoothing":
        return ExponentialSmoothingForecaster()
    raise ValueError(f"Unknown model: {name}")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) == 0:
        return {"rmse": 0.0, "mae": 0.0, "mape": 0.0, "r2": 0.0}
    preds = np.clip(y_pred.astype(float), 1.0, None)
    y = y_true.astype(float)
    rmse = float(np.sqrt(mean_squared_error(y, preds)))
    mae = float(mean_absolute_error(y, preds))
    mask = y > 0
    mape = float(np.mean(np.abs((y[mask] - preds[mask]) / y[mask])) * 100) if mask.any() else 0.0
    r2 = float(r2_score(y, preds)) if len(y) > 1 else 0.0
    return {
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "mape": round(mape, 2),
        "r2": round(r2, 4),
    }


def generate_confidence_intervals(
    forecast_df: pd.DataFrame,
    rmse: float,
    floor: float = 1.0,
) -> pd.DataFrame:
    out = forecast_df.copy()
    if "yhat_lower" not in out.columns or "yhat_upper" not in out.columns:
        half = CONFIDENCE_Z * rmse
        out["yhat_lower"] = (out["yhat"] - half).clip(lower=0)
        out["yhat_upper"] = out["yhat"] + half
    out["yhat"] = out["yhat"].clip(lower=floor)
    return out
