"""Feature engineering for commodity-state price forecasting."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from forecasting.config import (
    EXOGENOUS_FEATURE_COLS,
    FACTOR_TO_EXOGENOUS,
    FESTIVAL_DEMAND_BY_MONTH,
    HARVEST_PEAK_MONTHS,
    LAG_MONTHS,
    ROLL_WINDOWS,
    SEASON_MAP,
)


def season_label(month: int) -> str:
    return SEASON_MAP.get(month, "kharif")


def effective_lags(n_months: int) -> tuple[int, ...]:
    """Shorter histories use smaller lags so ML models get enough training rows."""
    if n_months >= 20:
        return LAG_MONTHS
    if n_months >= 14:
        return (1, 2, 3, 6)
    return (1, 2, 3)


def effective_roll_windows(n_months: int) -> tuple[int, ...]:
    if n_months >= 20:
        return ROLL_WINDOWS
    return (3, 6) if n_months >= 10 else (3,)


def fit_encoders(price_df: pd.DataFrame) -> dict[str, LabelEncoder]:
    encoders: dict[str, LabelEncoder] = {}
    for col in ("state", "commodity"):
        le = LabelEncoder()
        le.fit(sorted(price_df[col].dropna().unique()))
        encoders[col] = le
    return encoders


def _encode(value: str, encoder: LabelEncoder) -> int:
    if value in encoder.classes_:
        return int(encoder.transform([value])[0])
    return 0


def _festival_indicator(month: int) -> float:
    return float(FESTIVAL_DEMAND_BY_MONTH.get(month, 0.5))


def _harvest_indicator(month: int) -> float:
    season = season_label(month)
    peaks = HARVEST_PEAK_MONTHS.get(season, ())
    if month in peaks:
        return 1.0
    if any(abs(month - p) == 1 for p in peaks):
        return 0.5
    return 0.0


def _arrivals_trend(arrivals: pd.Series) -> float:
    if len(arrivals) < 4:
        return 0.0
    recent = float(arrivals.tail(3).mean())
    prior = float(arrivals.iloc[-6:-3].mean()) if len(arrivals) >= 6 else float(arrivals.iloc[:-3].mean())
    if prior <= 0:
        return 0.0
    return float((recent - prior) / prior)


def build_features(
    monthly: pd.DataFrame,
    encoders: dict[str, LabelEncoder],
    target_idx: int,
    history_override: Optional[pd.DataFrame] = None,
    forecast_row: Optional[pd.Series] = None,
) -> dict[str, float]:
    """Backward-compatible alias for engineer_features."""
    return engineer_features(
        monthly, encoders, target_idx,
        history_override=history_override,
        forecast_row=forecast_row,
    )


def engineer_features(
    monthly: pd.DataFrame,
    encoders: dict[str, LabelEncoder],
    target_idx: int,
    weekly: Optional[pd.DataFrame] = None,
    history_override: Optional[pd.DataFrame] = None,
    forecast_row: Optional[pd.Series] = None,
    exogenous_overrides: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """
    Build feature vector for row at target_idx using only prior history.
    exogenous_overrides: optional live driver values keyed by factor id or column name.
    """
    hist = history_override if history_override is not None else monthly.iloc[: target_idx + 1]
    row = forecast_row if forecast_row is not None else monthly.iloc[target_idx]

    ds = pd.Timestamp(row["ds"])
    prices = hist["y"].dropna().astype(float)
    arrivals = hist["arrivals"].astype(float)

    feats: dict[str, float] = {}
    n_months = len(monthly) if history_override is None else len(hist)
    lags = effective_lags(max(n_months, len(prices)))
    roll_ws = effective_roll_windows(max(n_months, len(prices)))

    for lag in LAG_MONTHS:
        if lag in lags:
            feats[f"lag_{lag}"] = float(prices.iloc[-lag]) if len(prices) >= lag else float(prices.iloc[-1])
        else:
            feats[f"lag_{lag}"] = float(prices.iloc[-1])

    for w in ROLL_WINDOWS:
        if w not in roll_ws:
            feats[f"roll_mean_{w}"] = float(prices.mean())
            feats[f"roll_std_{w}"] = 0.0
            feats[f"roll_vol_{w}"] = 0.0
            continue
        tail = prices.tail(w)
        feats[f"roll_mean_{w}"] = float(tail.mean())
        feats[f"roll_std_{w}"] = float(tail.std()) if len(tail) > 1 else 0.0
        pct = tail.pct_change().dropna()
        feats[f"roll_vol_{w}"] = float(pct.std() * 100) if len(pct) else 0.0

    feats["month"] = float(ds.month)
    feats["quarter"] = float((ds.month - 1) // 3 + 1)
    feats["year"] = float(ds.year)

    season = season_label(ds.month)
    feats["season_kharif"] = 1.0 if season == "kharif" else 0.0
    feats["season_rabi"] = 1.0 if season == "rabi" else 0.0
    feats["season_zaid"] = 1.0 if season == "zaid" else 0.0

    feats["state_enc"] = float(_encode(str(row["state"]), encoders["state"]))
    feats["commodity_enc"] = float(_encode(str(row["commodity"]), encoders["commodity"]))

    feats["arrivals"] = float(row.get("arrivals", 0))
    feats["arrivals_lag_1"] = float(arrivals.iloc[-2]) if len(arrivals) >= 2 else float(arrivals.iloc[-1])
    feats["arrivals_roll_mean_3"] = float(arrivals.tail(3).mean())
    feats["arrivals_trend"] = _arrivals_trend(arrivals)
    feats["market_days"] = float(row.get("market_days", 0))
    feats["price_spread"] = float(row.get("price_spread", 0))

    feats["festival_indicator"] = _festival_indicator(ds.month)
    feats["harvest_indicator"] = _harvest_indicator(ds.month)
    feats["seasonal_demand_idx"] = feats["festival_indicator"]

    # Weekly momentum hook when available
    if weekly is not None and not weekly.empty:
        w_cutoff = ds - pd.Timedelta(days=28)
        w_recent = weekly[(weekly["ds"] > w_cutoff) & (weekly["ds"] <= ds)]
        feats["weekly_price_mean"] = float(w_recent["y"].mean()) if not w_recent.empty else float(prices.iloc[-1])
    else:
        feats["weekly_price_mean"] = float(prices.iloc[-1])

    # Exogenous drivers — neutral defaults; overridable when live feeds connect
    for col in EXOGENOUS_FEATURE_COLS:
        feats[col] = 0.0

    if exogenous_overrides:
        for key, val in exogenous_overrides.items():
            col = FACTOR_TO_EXOGENOUS.get(key, key)
            if col in feats:
                feats[col] = float(val)

    return feats


def feature_column_order() -> list[str]:
    cols: list[str] = []
    for lag in LAG_MONTHS:
        cols.append(f"lag_{lag}")
    for w in ROLL_WINDOWS:
        cols.extend([f"roll_mean_{w}", f"roll_std_{w}", f"roll_vol_{w}"])
    cols.extend([
        "month", "quarter", "year",
        "season_kharif", "season_rabi", "season_zaid",
        "state_enc", "commodity_enc",
        "arrivals", "arrivals_lag_1", "arrivals_roll_mean_3", "arrivals_trend",
        "market_days", "price_spread",
        "festival_indicator", "harvest_indicator", "seasonal_demand_idx",
        "weekly_price_mean",
    ])
    cols.extend(EXOGENOUS_FEATURE_COLS)
    return cols


FEATURE_COLUMNS = feature_column_order()


def features_to_matrix(feature_rows: list[dict[str, float]]) -> np.ndarray:
    return np.array([[row[c] for c in FEATURE_COLUMNS] for row in feature_rows], dtype=float)


def build_training_set(
    monthly: pd.DataFrame,
    encoders: dict[str, LabelEncoder],
    weekly: Optional[pd.DataFrame] = None,
    exogenous_overrides: Optional[dict[str, float]] = None,
) -> tuple[np.ndarray, np.ndarray, list[int], list[pd.Timestamp]]:
    """Build supervised rows using adaptive lags for shorter histories."""
    max_lag = max(effective_lags(len(monthly)))
    X_rows: list[dict[str, float]] = []
    y_vals: list[float] = []
    indices: list[int] = []
    dates: list[pd.Timestamp] = []

    start_idx = max_lag if len(monthly) > max_lag else max(2, len(monthly) // 3)
    for i in range(start_idx, len(monthly)):
        feats = engineer_features(
            monthly, encoders, i - 1, weekly=weekly, exogenous_overrides=exogenous_overrides
        )
        X_rows.append(feats)
        y_vals.append(float(monthly.iloc[i]["y"]))
        indices.append(i)
        dates.append(pd.Timestamp(monthly.iloc[i]["ds"]))

    return features_to_matrix(X_rows), np.array(y_vals, dtype=float), indices, dates
