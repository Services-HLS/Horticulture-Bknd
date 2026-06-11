"""Load horticulture market prices from MySQL (RDS) — Tomato & Potato only."""

import os
import logging
import time
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import pymysql
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

TABLE_NAME = "Market_Level_Daily_Data"
ALLOWED_COMMODITIES = ("Tomato", "Potato")

_CACHE_DIR = Path(__file__).resolve().parent / ".cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
_CACHE_MAX_AGE_HOURS = int(os.getenv("PRICE_CACHE_HOURS", "12"))


def _connect():
    load_dotenv()
    return pymysql.connect(
        host=os.getenv("DB_HOST", "").strip(),
        user=os.getenv("DB_USER", "").strip(),
        password=os.getenv("DB_PASSWORD", "").strip(),
        database=os.getenv("DB_SCHEMA", "").strip(),
        port=int((os.getenv("DB_PORT") or "3306").strip()),
        connect_timeout=25,
        charset="utf8mb4",
    )


def _cache_path(commodity_list: list[str]) -> Path:
    key = "-".join(sorted(c.lower().replace(" ", "_") for c in commodity_list))
    return _CACHE_DIR / f"prices_{key}.parquet"


def _compact_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory footprint for large mandi datasets (important on Render 512MB)."""
    for col in ("modal_price", "min_price", "max_price", "arrivals"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    for col in ("state", "commodity", "market", "variety", "unit", "source"):
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


def _load_from_cache(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    age_h = (time.time() - path.stat().st_mtime) / 3600
    if age_h >= _CACHE_MAX_AGE_HOURS:
        return None
    try:
        df = _compact_dtypes(pd.read_parquet(path))
        logger.info("Loaded %d rows from price cache (%.1fh old)", len(df), age_h)
        return df
    except Exception as exc:
        logger.warning("Price cache read failed: %s", exc)
        return None


def load_market_prices(
    commodities: Optional[Iterable[str]] = None,
) -> Optional[pd.DataFrame]:
    """Load daily mandi prices for Tomato and Potato (default)."""
    commodity_list = [c for c in (commodities or ALLOWED_COMMODITIES) if c]
    if not commodity_list:
        commodity_list = list(ALLOWED_COMMODITIES)

    cache_file = _cache_path(commodity_list)
    cached = _load_from_cache(cache_file)
    if cached is not None and not cached.empty:
        return cached

    placeholders = ", ".join(["%s"] * len(commodity_list))
    query = f"""
        SELECT
            date,
            state_name AS state,
            commodity_name AS commodity,
            market_name AS market,
            variety_name AS variety,
            modal_price_rs_per_qtl AS modal_price,
            min_price_rs_per_qtl AS min_price,
            max_price_rs_per_qtl AS max_price,
            arrivals_mt AS arrivals
        FROM `{TABLE_NAME}`
        WHERE commodity_name IN ({placeholders})
          AND modal_price_rs_per_qtl > 0
          AND modal_price_rs_per_qtl < 200000
          AND date IS NOT NULL
    """

    conn = _connect()
    try:
        df = pd.read_sql(query, conn, params=commodity_list)
    finally:
        conn.close()

    if df.empty:
        return None

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "modal_price", "commodity", "state"])
    df = _compact_dtypes(df)
    df["unit"] = "Quintal"
    df["source"] = "mysql"

    try:
        df.to_parquet(cache_file, index=False)
    except Exception as exc:
        logger.warning("Could not write price cache: %s", exc)

    logger.info(
        "Loaded MySQL price data: %d rows (%s)",
        len(df),
        ", ".join(sorted(df["commodity"].unique())),
    )
    return df


def load_monthly_supply_from_prices(price_df: pd.DataFrame) -> pd.DataFrame:
    """Derive monthly market arrivals from the MySQL price dataset."""
    if price_df is None or price_df.empty or "arrivals" not in price_df.columns:
        return pd.DataFrame()

    df = price_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["arrivals"] = pd.to_numeric(df["arrivals"], errors="coerce").fillna(0)

    monthly = (
        df.groupby(["commodity", "state", "year", "month"], as_index=False)
        .agg(
            arrivals_mt=("arrivals", "sum"),
            avg_price=("modal_price", "mean"),
            market_days=("date", "nunique"),
        )
    )
    monthly["period"] = (
        monthly["year"].astype(int).astype(str).str.zfill(4)
        + "-"
        + monthly["month"].astype(int).astype(str).str.zfill(2)
    )
    return monthly
