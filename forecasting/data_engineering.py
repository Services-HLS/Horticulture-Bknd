"""Data preparation, cleaning, and multi-granularity aggregations."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from forecasting.config import MIN_DAILY_ROWS, MIN_MONTHLY_ROWS, PREFERRED_HISTORY_MONTHS, SEASON_MAP


def _season(month: int) -> str:
    return SEASON_MAP.get(month, "kharif")


def _remove_price_outliers(daily: pd.DataFrame) -> pd.DataFrame:
    """IQR-based outlier removal on daily modal prices per series."""
    if daily.empty or len(daily) < 20:
        return daily

    prices = daily["modal_price"].astype(float)
    q1, q3 = prices.quantile(0.25), prices.quantile(0.75)
    iqr = q3 - q1
    if iqr <= 0:
        return daily

    lower = max(q1 - 1.5 * iqr, 0)
    upper = q3 + 1.5 * iqr
    return daily[(prices >= lower) & (prices <= upper)].copy()


def _fill_missing_arrivals(daily: pd.DataFrame) -> pd.DataFrame:
    out = daily.copy()
    if "arrivals" not in out.columns:
        out["arrivals"] = 0.0
    out["arrivals"] = pd.to_numeric(out["arrivals"], errors="coerce")
    out["arrivals"] = out.groupby(
        [out["date"].dt.month], group_keys=False
    )["arrivals"].transform(lambda s: s.fillna(s.median()))
    out["arrivals"] = out["arrivals"].fillna(0.0)
    return out


def prepare_data(
    price_df: pd.DataFrame,
    commodity: str,
    state: str,
    min_history_months: int = PREFERRED_HISTORY_MONTHS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Clean daily data and build monthly, weekly, and seasonal aggregates.

    Returns:
        monthly, weekly, seasonal DataFrames and a metadata dict.
    """
    filtered = price_df[
        (price_df["commodity"] == commodity) &
        (price_df["state"] == state)
    ].copy()

    meta: dict = {
        "commodity": commodity,
        "state": state,
        "daily_rows_raw": len(filtered),
        "sufficient_daily": len(filtered) >= MIN_DAILY_ROWS,
    }

    if filtered.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), meta

    filtered["date"] = pd.to_datetime(filtered["date"], errors="coerce")
    filtered = filtered.dropna(subset=["date", "modal_price"])
    filtered["modal_price"] = pd.to_numeric(filtered["modal_price"], errors="coerce")
    filtered = filtered.dropna(subset=["modal_price"])
    filtered = filtered[filtered["modal_price"] > 0]

    # Prefer 5+ years when available
    max_date = filtered["date"].max()
    if pd.notna(max_date):
        cutoff = max_date - pd.DateOffset(months=min_history_months)
        long_history = filtered[filtered["date"] >= cutoff]
        if len(long_history) >= MIN_DAILY_ROWS:
            filtered = long_history

    filtered = _remove_price_outliers(filtered)
    filtered = _fill_missing_arrivals(filtered)

    meta["daily_rows_clean"] = len(filtered)
    meta["date_from"] = str(filtered["date"].min().date()) if not filtered.empty else None
    meta["date_to"] = str(filtered["date"].max().date()) if not filtered.empty else None

    monthly = (
        filtered.set_index("date")
        .resample("ME")
        .agg(
            y=("modal_price", "mean"),
            arrivals=("arrivals", "sum"),
            min_price=("modal_price", "min"),
            max_price=("modal_price", "max"),
            market_days=("modal_price", "count"),
        )
        .reset_index()
        .rename(columns={"date": "ds"})
    )
    monthly = monthly.dropna(subset=["y"])
    monthly["commodity"] = commodity
    monthly["state"] = state
    monthly["price_spread"] = monthly["max_price"] - monthly["min_price"]
    monthly["month"] = monthly["ds"].dt.month
    monthly["quarter"] = monthly["ds"].dt.quarter
    monthly["year"] = monthly["ds"].dt.year
    monthly["season"] = monthly["month"].map(_season)

    # Interpolate sparse monthly gaps (max 2 consecutive missing months)
    monthly = monthly.sort_values("ds").reset_index(drop=True)
    monthly["y"] = monthly["y"].interpolate(method="linear", limit=2)
    monthly["arrivals"] = monthly["arrivals"].interpolate(method="linear", limit=2).fillna(0)
    monthly = monthly.dropna(subset=["y"])

    weekly = (
        filtered.set_index("date")
        .resample("W")
        .agg(
            y=("modal_price", "mean"),
            arrivals=("arrivals", "sum"),
            market_days=("modal_price", "count"),
        )
        .reset_index()
        .rename(columns={"date": "ds"})
    )
    weekly["commodity"] = commodity
    weekly["state"] = state

    seasonal = (
        monthly.groupby(["year", "season"], as_index=False)
        .agg(
            y=("y", "mean"),
            arrivals=("arrivals", "sum"),
            market_days=("market_days", "sum"),
        )
    )

    meta["monthly_rows"] = len(monthly)
    meta["weekly_rows"] = len(weekly)
    meta["years_available"] = int(monthly["year"].nunique()) if not monthly.empty else 0

    return monthly, weekly, seasonal, meta


def history_cutoff(period: str) -> Optional[pd.Timestamp]:
    period_days = {"1m": 30, "3m": 90, "6m": 180, "1y": 365}
    days = period_days.get(period)
    if days is None:
        return None
    return pd.Timestamp(date.today() - timedelta(days=days))


def _effective_period(history_period: str) -> str:
    return history_period if history_period != "all" else "1y"


def slice_training_window(
    monthly: pd.DataFrame,
    weekly: pd.DataFrame,
    history_period: str,
    min_months: int = MIN_MONTHLY_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Limit model training to the requested history window (default: 1 year)."""
    effective = _effective_period(history_period)
    cutoff = history_cutoff(effective)
    if cutoff is None:
        return monthly, weekly

    train_monthly = monthly[monthly["ds"] >= cutoff].copy()
    if len(train_monthly) < min_months:
        train_monthly = monthly.tail(max(min_months, min(12, len(monthly)))).copy()

    train_weekly = weekly[weekly["ds"] >= train_monthly["ds"].min()].copy() if not weekly.empty else weekly
    return train_monthly, train_weekly


def display_monthly_slice(
    monthly: pd.DataFrame,
    history_period: str,
) -> pd.DataFrame:
    """Chart history window — last 12 months when period is 1y."""
    effective = _effective_period(history_period)
    cutoff = history_cutoff(effective)
    if cutoff is not None:
        display = monthly[monthly["ds"] >= cutoff]
        if display.empty:
            display = monthly.tail(min(12, len(monthly)))
    else:
        display = monthly.tail(min(12, len(monthly)))
    return display
