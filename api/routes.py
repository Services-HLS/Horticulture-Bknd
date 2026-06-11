"""Main FastAPI routes for the Horticulture Analytics Platform."""

from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, and_
from datetime import date, timedelta
from typing import Optional
import threading
import pandas as pd
import logging

from database import get_db, CropPrice, CropProduction
from mysql_loader import ALLOWED_COMMODITIES, load_monthly_supply_from_prices
from api.gemini_ai import generate_crop_summary, answer_query, generate_voice_response

logger = logging.getLogger(__name__)
router = APIRouter()

PERIOD_DAYS = {"1m": 30, "3m": 90, "6m": 180, "1y": 365}

# Fallbacks when MySQL cache is empty (voice/AI endpoints only)
STATES: list[str] = []
ALL_COMMODITIES: dict[str, dict] = {"Tomato": {}, "Potato": {}}


def period_cutoff(period: str) -> Optional[pd.Timestamp]:
    days = PERIOD_DAYS.get(period)
    if days is None:
        return None
    return pd.Timestamp(date.today() - timedelta(days=days))


def filter_df_by_period(df: pd.DataFrame, period: str, date_col: str = "date") -> pd.DataFrame:
    cutoff = period_cutoff(period)
    if cutoff is None or df.empty:
        return df
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    return out[out[date_col] >= cutoff]


def filter_monthly_by_period(df: pd.DataFrame, period: str) -> pd.DataFrame:
    cutoff = period_cutoff(period)
    if cutoff is None or df.empty:
        return df
    cutoff_str = cutoff.strftime("%Y-%m")
    return df[df["period"] >= cutoff_str]


# In-memory cache (MySQL only)
_price_cache: Optional[pd.DataFrame] = None
_monthly_supply_cache: Optional[pd.DataFrame] = None
_data_source: str = "mysql"
_price_cache_lock = threading.Lock()
_data_ready: bool = False


def _is_real_source() -> bool:
    return _data_source == "mysql"


def _load_mysql_prices() -> Optional[pd.DataFrame]:
    """Load Tomato & Potato prices from MySQL (with local parquet cache)."""
    try:
        from mysql_loader import load_market_prices
        return load_market_prices()
    except Exception as e:
        logger.warning("Could not load MySQL prices: %s", e)
        return None


def is_data_ready() -> bool:
    return _data_ready and _price_cache is not None


def get_price_df() -> pd.DataFrame:
    global _price_cache, _data_source, _data_ready
    if _price_cache is not None:
        return _price_cache

    with _price_cache_lock:
        if _price_cache is not None:
            return _price_cache
        mysql_df = _load_mysql_prices()
        if mysql_df is None or mysql_df.empty:
            raise HTTPException(
                503,
                "MySQL price data unavailable. Check DB connection and Market_Level_Daily_Data table.",
            )
        _price_cache = mysql_df
        _data_source = "mysql"
        _data_ready = True
        logger.info("Using MySQL market data (%d rows)", len(_price_cache))
    return _price_cache


def get_monthly_supply_df() -> pd.DataFrame:
    global _monthly_supply_cache
    if _monthly_supply_cache is None:
        _monthly_supply_cache = load_monthly_supply_from_prices(get_price_df())
    return _monthly_supply_cache


@router.get("/health")
async def health_check():
    return {
        "status": "ok" if is_data_ready() else "loading",
        "service": "Horticulture Analytics API",
        "data_ready": is_data_ready(),
    }


@router.get("/meta/data_quality")
async def get_data_quality():
    """Return data source information — real vs. mock."""
    df = get_price_df()
    return {
        "data_source": _data_source,
        "is_real_data": _is_real_source(),
        "total_records": len(df),
        "date_range": {
            "from": str(df["date"].min().date()) if not df.empty else None,
            "to":   str(df["date"].max().date()) if not df.empty else None,
        },
        "commodities": sorted(df["commodity"].unique().tolist()) if not df.empty else [],
        "states":      sorted(df["state"].unique().tolist()) if not df.empty else [],
        "unique_markets": int(df["market"].nunique()) if "market" in df.columns and not df.empty else 0,
        "source_note": "Live mandi prices from MySQL (Tomato & Potato, all states)",
    }


@router.get("/meta/states")
async def get_states():
    """List all available states — from real data when available."""
    df = get_price_df()
    states = sorted(df["state"].unique().tolist()) if not df.empty else []
    return {"states": states, "data_source": _data_source}


@router.get("/meta/commodities")
async def get_commodities():
    """List commodities available in the active dataset (Tomato & Potato only)."""
    commodities = list(ALLOWED_COMMODITIES)
    return {
        "commodities": commodities,
        "by_category": {
            "vegetables": commodities,
            "fruits": [],
            "spices": [],
        }
    }


@router.get("/prices/trend")
async def get_price_trend(
    commodity: str = Query("Tomato"),
    states: str = Query("Karnataka,Tamil Nadu,Maharashtra"),
    period: str = Query("1y", description="1m, 3m, 6m, 1y, 3y, 5y"),
    granularity: str = Query("monthly", description="weekly, monthly")
):
    """Get price trend data for comparison across states."""
    df = get_price_df()

    state_list = [s.strip() for s in states.split(",")]
    filtered = filter_df_by_period(
        df[(df["commodity"] == commodity) & (df["state"].isin(state_list))],
        period,
    ).copy()

    if filtered.empty:
        raise HTTPException(404, f"No data found for {commodity} in {states}")

    freq = "W" if granularity == "weekly" else "ME"
    result: dict[str, list] = {}
    filtered = filtered.sort_values("date")
    grouped = (
        filtered.set_index("date")
        .groupby("state")["modal_price"]
        .resample(freq)
        .mean()
        .dropna()
        .reset_index()
    )
    for state in state_list:
        state_rows = grouped[grouped["state"] == state]
        if state_rows.empty:
            continue
        points = []
        for row in state_rows.itertuples(index=False):
            ts = pd.Timestamp(row.date)
            date_label = ts.strftime("%Y-%m") if granularity == "monthly" else str(ts.date())
            points.append({"date": date_label, "price": round(float(row.modal_price), 2)})
        result[state] = points

    return {
        "commodity": commodity,
        "period": period,
        "granularity": granularity,
        "unit": "INR per Quintal",
        "data": result
    }


@router.get("/prices/latest")
async def get_latest_prices(
    commodities: str = Query("Tomato,Potato"),
    states: str = Query("Karnataka,Tamil Nadu,Maharashtra,Gujarat,Punjab"),
    period: str = Query("1m"),
):
    """Get latest price snapshot for Tomato & Potato."""
    df = get_price_df()
    commodity_list = [c.strip() for c in commodities.split(",") if c.strip() in ALLOWED_COMMODITIES]
    if not commodity_list:
        commodity_list = list(ALLOWED_COMMODITIES)
    state_list = [s.strip() for s in states.split(",")]
    days = PERIOD_DAYS.get(period)
    cutoff = period_cutoff(period) if days else None

    base = df[df["commodity"].isin(commodity_list) & df["state"].isin(state_list)].copy()
    if base.empty:
        return {"unit": "INR per Quintal", "period": period, "data": []}

    base["date"] = pd.to_datetime(base["date"])

    if cutoff is not None:
        recent = base[base["date"] >= cutoff]
        older = base[
            (base["date"] >= pd.Timestamp(date.today() - timedelta(days=days * 2))) &
            (base["date"] < cutoff)
        ]
    else:
        mid = base["date"].median()
        recent = base[base["date"] >= mid]
        older = base[base["date"] < mid]

    if recent.empty:
        return {"unit": "INR per Quintal", "period": period, "data": []}

    avg_by_pair = recent.groupby(["commodity", "state"], as_index=False)["modal_price"].mean()
    prev_by_pair = (
        older.groupby(["commodity", "state"])["modal_price"].mean().reset_index()
        if not older.empty else pd.DataFrame(columns=["commodity", "state", "modal_price"])
    )
    latest_rows = base.loc[base.groupby(["commodity", "state"])["date"].idxmax()]

    result = []
    for _, row in avg_by_pair.iterrows():
        commodity, state = row["commodity"], row["state"]
        latest = latest_rows[
            (latest_rows["commodity"] == commodity) & (latest_rows["state"] == state)
        ]
        latest_price = float(latest.iloc[0]["modal_price"]) if not latest.empty else float(row["modal_price"])
        latest_date = str(pd.Timestamp(latest.iloc[0]["date"]).date()) if not latest.empty else None
        prev = prev_by_pair[
            (prev_by_pair["commodity"] == commodity) & (prev_by_pair["state"] == state)
        ]
        prev_avg = float(prev["modal_price"].iloc[0]) if not prev.empty else float(row["modal_price"])
        avg = float(row["modal_price"])
        change_pct = ((avg - prev_avg) / prev_avg * 100) if prev_avg > 0 else 0
        result.append({
            "commodity": commodity,
            "state": state,
            "avg_price_30d": round(avg, 2),
            "latest_price": round(latest_price, 2),
            "latest_date": latest_date,
            "change_30d_pct": round(change_pct, 2),
            "trend": "UP" if change_pct > 2 else "DOWN" if change_pct < -2 else "STABLE",
        })

    return {"unit": "INR per Quintal", "period": period, "data": result}


@router.get("/prices/heatmap")
async def get_price_heatmap(
    commodity: str = Query("Tomato"),
    period: str = Query("3m")
):
    """Get state-wise price heatmap data."""
    df = get_price_df()
    filtered = filter_df_by_period(
        df[df["commodity"] == commodity],
        period,
    )

    state_avg = filtered.groupby("state")["modal_price"].agg(["mean", "std", "count"]).reset_index()
    state_avg.columns = ["state", "avg_price", "std_price", "data_points"]

    rows = []
    for _, row in state_avg.iterrows():
        avg = float(row["avg_price"]) if pd.notna(row["avg_price"]) else 0
        std = float(row["std_price"]) if pd.notna(row["std_price"]) else 0
        vol = round(std / avg * 100, 2) if avg > 0 else 0
        rows.append({
            "state": row["state"],
            "avg_price": round(avg, 2),
            "volatility": vol,
            "data_points": int(row["data_points"])
        })

    return {
        "commodity": commodity,
        "period": period,
        "unit": "INR per Quintal",
        "data": rows
    }


@router.get("/production/trend")
async def get_production_trend(
    commodity: str = Query("Tomato"),
    states: str = Query("Karnataka,Tamil Nadu,Maharashtra,Gujarat"),
    period: str = Query("all"),
):
    """Monthly market arrivals and average price from MySQL."""
    df = get_monthly_supply_df()
    state_list = [s.strip() for s in states.split(",")]

    filtered = filter_monthly_by_period(
        df[(df["commodity"] == commodity) & (df["state"].isin(state_list))],
        period,
    ).sort_values(["year", "month"])

    result = {}
    for state in state_list:
        state_data = filtered[filtered["state"] == state]
        if state_data.empty:
            continue
        result[state] = [
            {
                "month": row["period"],
                "arrivals_mt": round(float(row["arrivals_mt"]), 2),
                "avg_price": round(float(row["avg_price"]), 2),
                "market_days": int(row["market_days"]),
            }
            for _, row in state_data.iterrows()
        ]

    return {
        "commodity": commodity,
        "period": period,
        "granularity": "monthly",
        "unit_arrivals": "MT",
        "unit_price": "INR per Quintal",
        "data_source": "mysql",
        "data": result,
    }


@router.get("/forecast/price")
async def get_price_forecast(
    commodity: str = Query("Tomato"),
    state: str = Query("Karnataka"),
    months: int = Query(5, ge=3, le=24),
    period: str = Query("all"),
):
    """Get monthly price forecast for a commodity in a state."""
    from forecasting.price_forecaster import forecast_commodity_price
    df = get_price_df()
    result = forecast_commodity_price(df, commodity, state, months, history_period=period)
    if "error" in result:
        raise HTTPException(422, result["error"])
    return result


# ── 15-Factor Scenario Forecast ────────────────────────────────────────
from pydantic import BaseModel as PydanticBase

class SuddenEvent(PydanticBase):
    id: str
    severity: int = 50          # 0-100
    duration_weeks: int = 2
    start_week: int = 1         # which forecast week the event begins (1-based)
    label: Optional[str] = None

class ScenarioForecastRequest(PydanticBase):
    commodity: str = "Tomato"
    state: str = "Karnataka"
    months: int = 5
    period: str = "all"
    factors: Optional[dict] = None       # {factor_id: -100..+100}
    sudden_events: Optional[list] = None # list of SuddenEvent dicts


FACTOR_CATALOGUE = [
    {"id": "rainfall",        "label": "Rainfall / Monsoon",      "icon": "🌧️",
     "direction": "inverse",  "unit": "mm deviation from normal",
     "source": "IMD (imd.gov.in)", "source_status": "manual",
     "tooltip": "Good rainfall boosts crop yield → supply ↑ → price ↓. Deficit triggers drought risk."},
    {"id": "temperature",     "label": "Temperature Extremes",     "icon": "🌡️",
     "direction": "direct",   "unit": "°C above/below seasonal avg",
     "source": "IMD (imd.gov.in)", "source_status": "manual",
     "tooltip": "Heat waves damage crops, cold waves affect tender crops. Both cause supply shocks → price ↑."},
    {"id": "fuel_price",      "label": "Diesel / Fuel Price",      "icon": "⛽",
     "direction": "direct",   "unit": "₹/litre above baseline",
     "source": "PPAC (ppac.gov.in)", "source_status": "manual",
     "tooltip": "Every ₹5/litre rise in diesel raises transport cost ~3-5% → mandi arrival price ↑."},
    {"id": "cpi_inflation",   "label": "CPI Food Inflation",       "icon": "📈",
     "direction": "direct",   "unit": "% above RBI target (4%)",
     "source": "MOSPI (mospi.gov.in)", "source_status": "manual",
     "tooltip": "High food inflation signals broad price pressure — correlated with horticulture prices."},
    {"id": "wpi_veg",         "label": "WPI Vegetable Index",      "icon": "🥦",
     "direction": "direct",   "unit": "index points vs last month",
     "source": "DPIIT / MOSPI", "source_status": "manual",
     "tooltip": "WPI Vegetable sub-index is a leading indicator for mandi wholesale price movement."},
    {"id": "arrivals",        "label": "Market Arrivals (Supply)", "icon": "🚛",
     "direction": "inverse",  "unit": "% above 3-month avg",
     "source": "Agmarknet ✅ LIVE", "source_status": "live",
     "tooltip": "High mandi arrivals = oversupply → price falls. Real data from Agmarknet. Inverse impact."},
    {"id": "cold_storage",    "label": "Cold Storage Availability","icon": "🧊",
     "direction": "inverse",  "unit": "% utilisation vs capacity",
     "source": "NHB / State Warehousing Corp", "source_status": "manual",
     "tooltip": "Available cold storage allows farmers to hold crop back → stabilises price from crashing."},
    {"id": "msp_change",      "label": "MSP Announcement",         "icon": "🏛️",
     "direction": "direct",   "unit": "% hike in MSP vs last year",
     "source": "CACP / DAC&FW", "source_status": "manual",
     "tooltip": "Minimum Support Price hike sets a higher floor — farmers hold produce awaiting MSP."},
    {"id": "export_policy",   "label": "Export / Import Policy",   "icon": "🚢",
     "direction": "inverse",  "unit": "policy tightness score",
     "source": "DGFT (dgft.gov.in)", "source_status": "manual",
     "tooltip": "Export ban creates domestic surplus → price ↓. Import duty removal → cheaper imports compete."},
    {"id": "festival_demand", "label": "Festival / Seasonal Demand","icon": "🎉",
     "direction": "direct",   "unit": "demand index (calendar-based)",
     "source": "Built-in seasonal calendar", "source_status": "live",
     "tooltip": "Navratri, Diwali, Pongal, weddings spike vegetable/fruit demand by 15-30% for 1-3 weeks."},
    {"id": "crop_area",       "label": "Crop Area Sown",           "icon": "🌾",
     "direction": "inverse",  "unit": "% vs last year (kharif/rabi)",
     "source": "State Agri Dept / DAC&FW", "source_status": "manual",
     "tooltip": "Larger sown area means bigger harvest in 3-4 months → future prices expected to fall."},
    {"id": "input_costs",     "label": "Input Costs (Fertilizer)", "icon": "🧪",
     "direction": "direct",   "unit": "% rise in urea/DAP price",
     "source": "FAI / Ministry of Chemicals", "source_status": "manual",
     "tooltip": "Higher fertilizer costs raise farm production cost → farmers seek higher price to break even."},
    {"id": "labor_wages",     "label": "Labor / MGNREGA Wages",    "icon": "👷",
     "direction": "direct",   "unit": "% above state minimum wage",
     "source": "Ministry of Rural Development", "source_status": "manual",
     "tooltip": "When MGNREGA wages compete with farm labor, agricultural labor cost rises → adds to price."},
    {"id": "road_strikes",    "label": "Transport / Lorry Strikes","icon": "🚫",
     "direction": "direct",   "unit": "affected routes (0-10 scale)",
     "source": "User Input / News", "source_status": "user",
     "tooltip": "Lorry or highway strikes cut mandi supply sharply. Even 2-day blockages cause 15-20% price spike."},
    {"id": "nafed_procure",   "label": "NAFED / Govt Procurement", "icon": "🏪",
     "direction": "direct",   "unit": "MT procured vs avg",
     "source": "NAFED (nafed.com)", "source_status": "manual",
     "tooltip": "Govt procurement creates artificial demand → supports floor price. Absence lets prices crash."},
]

SUDDEN_EVENT_CATALOGUE = [
    {"id": "disease_outbreak","label": "Crop Disease / Blight Outbreak",  "icon": "🦠",
     "color": "red",   "max_impact": +35,
     "description": "Bacterial/fungal disease reduces yield in affected areas. Tomato blight, Onion purple blotch, Potato late blight."},
    {"id": "flood",           "label": "Flood / Waterlogging",            "icon": "🌊",
     "color": "blue",  "max_impact": +25,
     "description": "Standing crop damage + road damage disrupts supply. Affects both production and transport."},
    {"id": "lorry_strike",    "label": "Lorry / Transport Strike",        "icon": "🚛",
     "color": "orange","max_impact": +20,
     "description": "Pan-India or regional lorry strikes cut mandi arrivals by 40-60% within days."},
    {"id": "drought",         "label": "Drought / Deficit Rainfall",      "icon": "☀️",
     "color": "yellow","max_impact": +30,
     "description": "Prolonged dry spell stunts crop growth. Impact visible 2-4 months later in prices."},
    {"id": "cold_wave",       "label": "Cold Wave / Frost",               "icon": "❄️",
     "color": "cyan",  "max_impact": +18,
     "description": "Frost damages leafy vegetables, banana, papaya. Short but sharp supply shock."},
    {"id": "heat_wave",       "label": "Heat Wave (>42°C)",               "icon": "🔥",
     "color": "red",   "max_impact": +15,
     "description": "Extreme heat causes early spoilage, flower drop in tomato/chilli. Reduces effective supply."},
    {"id": "pest_attack",     "label": "Pest / Locust Attack",            "icon": "🐛",
     "color": "green", "max_impact": +28,
     "description": "Locust swarms or whitefly/mealybug outbreak can wipe out 20-50% of standing crop."},
    {"id": "export_ban",      "label": "Sudden Export Ban",               "icon": "🚫",
     "color": "purple","max_impact": -20,
     "description": "Govt bans export to control domestic prices. Creates surplus → price crashes."},
    {"id": "cold_storage_fail","label": "Cold Storage Failure / Fire",    "icon": "💥",
     "color": "orange","max_impact": +15,
     "description": "Loss of buffer stock leads to supply shortage 2-3 months after the event."},
    {"id": "govt_release",    "label": "Govt Buffer Stock Release",       "icon": "🏛️",
     "color": "teal",  "max_impact": -18,
     "description": "NAFED/FCI releases onion/potato buffer stock to cool prices in deficit markets."},
]


@router.post("/forecast/scenario")
async def get_scenario_forecast(req: ScenarioForecastRequest):
    """
    Enhanced forecast adjusted for 15 macro factors + sudden events.
    Returns both baseline and scenario-adjusted forecast for comparison.
    """
    from forecasting.price_forecaster import apply_scenario_to_forecast, forecast_commodity_price
    df = get_price_df()

    base = forecast_commodity_price(
        df, req.commodity, req.state, req.months, history_period=req.period
    )
    if "error" in base:
        raise HTTPException(422, base["error"])

    base_price = base["current_avg_price"]
    adjusted_points = apply_scenario_to_forecast(
        base["forecast_points"],
        req.factors or {},
        req.sudden_events or [],
        base_price,
    )

    # Compute scenario summary stats
    base_6m  = sum(p["predicted"] for p in base["forecast_points"]) / len(base["forecast_points"])
    adj_6m   = sum(p["adjusted"] for p in adjusted_points) / len(adjusted_points)
    pct_diff = (adj_6m - base_6m) / base_6m * 100 if base_6m > 0 else 0

    active_events = req.sudden_events or []
    active_factors = {k: v for k, v in (req.factors or {}).items() if abs(v) > 5}

    return {
        **base,
        "scenario_applied": True,
        "active_factors": active_factors,
        "active_events": active_events,
        "adjusted_forecast_points": adjusted_points,
        "scenario_summary": {
            "baseline_avg_6m": round(base_6m, 2),
            "adjusted_avg_6m": round(adj_6m, 2),
            "price_change_pct": round(pct_diff, 2),
            "direction": "UP" if pct_diff > 2 else "DOWN" if pct_diff < -2 else "STABLE",
            "n_factors_active": len(active_factors),
            "n_events_active": len(active_events),
        },
    }


@router.get("/forecast/factors")
async def get_factor_catalogue():
    """Return the 15 forecast factors with metadata."""
    return {
        "factors": FACTOR_CATALOGUE,
        "sudden_events": SUDDEN_EVENT_CATALOGUE,
        "data_source_note": {
            "live":   "Market arrivals factor uses live MySQL mandi data",
            "manual": "Requires manual lookup from government portals — enter current value",
            "user":   "User-reported ground truth — enter based on news/field information",
        }
    }


@router.get("/profitability")
async def get_profitability(
    commodity: str = Query("Tomato"),
    states: str = Query("Karnataka,Tamil Nadu,Maharashtra,Gujarat,Punjab,Haryana,West Bengal"),
    period: str = Query("all"),
):
    """Get profitability ranking for a commodity across states."""
    from forecasting.price_forecaster import calculate_profitability
    price_df = get_price_df()
    state_list = [s.strip() for s in states.split(",")]
    filtered = filter_df_by_period(price_df, period)

    results = calculate_profitability(filtered, pd.DataFrame(), commodity, state_list)
    return {
        "commodity": commodity,
        "period": period,
        "unit": "INR per Quintal",
        "data": results
    }


@router.get("/comparison/multi-commodity")
async def get_multi_commodity_comparison(
    states: str = Query("Karnataka,Maharashtra,Tamil Nadu"),
    period: str = Query("1y")
):
    """Compare multiple commodities profitability across states."""
    df = get_price_df()
    state_list = [s.strip() for s in states.split(",")]
    filtered = filter_df_by_period(
        df[df["state"].isin(state_list)],
        period if period in PERIOD_DAYS or period == "all" else "1y",
    )

    result = {}
    for state in state_list:
        state_data = filtered[filtered["state"] == state]
        commodity_stats = state_data.groupby("commodity")["modal_price"].agg(
            ["mean", "std"]
        ).reset_index()
        commodity_stats.columns = ["commodity", "avg_price", "std_price"]
        result[state] = {
            row["commodity"]: {
                "avg_price": round(float(row["avg_price"]), 2),
                "volatility": round(float(row["std_price"] / row["avg_price"] * 100) if row["avg_price"] > 0 else 0, 2)
            }
            for _, row in commodity_stats.iterrows()
        }

    return {"period": period, "states": state_list, "data": result}


@router.get("/ai/summary")
async def get_ai_summary(
    commodity: str = Query("Tomato"),
    states: str = Query("Karnataka,Tamil Nadu,Maharashtra,Gujarat,Punjab"),
    period: str = Query("all"),
):
    """Generate AI-powered market analysis summary."""
    df = get_price_df()
    state_list = [s.strip() for s in states.split(",")]
    days = PERIOD_DAYS.get(period)
    cutoff = period_cutoff(period)

    base = df[(df["commodity"] == commodity) & (df["state"].isin(state_list))]
    if cutoff is not None:
        filtered = base[base["date"] >= cutoff]
        older = base[
            (base["date"] >= pd.Timestamp(date.today() - timedelta(days=days * 2))) &
            (base["date"] < cutoff)
        ]
    else:
        mid = len(base) // 2
        older = base.iloc[:mid]
        filtered = base.iloc[mid:]

    current_avg = filtered["modal_price"].mean()
    prev_avg = older["modal_price"].mean() if not older.empty else current_avg
    yoy = ((current_avg - prev_avg) / prev_avg * 100) if prev_avg > 0 else 0
    volatility = filtered["modal_price"].pct_change().std() * 100

    price_data = {
        "current_avg": round(float(current_avg), 2),
        "yoy_change": round(float(yoy), 2),
        "volatility": round(float(volatility), 2),
        "trend": "RISING" if yoy > 5 else "FALLING" if yoy < -5 else "STABLE"
    }

    # Forecast data
    from forecasting.price_forecaster import calculate_profitability, forecast_commodity_price
    forecast_result = forecast_commodity_price(df, commodity, state_list[0], 12)
    forecast_data = {
        "forecast_3m": forecast_result.get("forecast_3m_price"),
        "forecast_6m": forecast_result.get("forecast_6m_price"),
        "change_3m": forecast_result.get("expected_change_3m_pct"),
        "change_6m": forecast_result.get("expected_change_6m_pct"),
    }

    profitability = calculate_profitability(
        filter_df_by_period(df, period), pd.DataFrame(), commodity, state_list
    )

    summary = await generate_crop_summary(commodity, price_data, forecast_data, profitability)

    return {
        "commodity": commodity,
        "period": period,
        "summary": summary,
        "price_data": price_data,
        "forecast_data": forecast_data,
        "top_states": profitability[:3]
    }


@router.post("/ai/query")
async def ask_ai(query: str, commodity: Optional[str] = None, state: Optional[str] = None):
    """Ask a natural language question about crop data."""
    df = get_price_df()

    context = {}
    if commodity:
        cutoff = pd.Timestamp(date.today() - timedelta(days=365))
        filtered = df[
            (df["commodity"] == commodity) &
            (df["date"] >= cutoff)
        ]
        context["commodity"] = commodity
        context["avg_price_1y"] = round(float(filtered["modal_price"].mean()), 2) if not filtered.empty else None
        context["states_in_data"] = sorted(STATES)

        if state:
            state_filtered = filtered[filtered["state"] == state]
            context["state_avg"] = round(float(state_filtered["modal_price"].mean()), 2) if not state_filtered.empty else None

    answer = await answer_query(query, context)
    return {"query": query, "answer": answer, "context": context}


@router.post("/ai/voice")
async def voice_query(query: str):
    """Handle voice query and return conversational response."""
    df = get_price_df()

    # Build quick context from query keywords
    context = {}
    query_lower = query.lower()

    for commodity in ALL_COMMODITIES:
        if commodity.lower() in query_lower:
            context["commodity"] = commodity
            recent = df[
                (df["commodity"] == commodity) &
                (df["date"] >= pd.Timestamp(date.today() - timedelta(days=30)))
            ]
            context["recent_avg_price"] = round(float(recent["modal_price"].mean()), 2) if not recent.empty else None
            break

    for state in STATES:
        if state.lower() in query_lower:
            context["state"] = state
            break

    response_text = await generate_voice_response(query, context)
    return {"response": response_text, "context_used": context}


@router.get("/dashboard/overview")
async def get_dashboard_overview(period: str = Query("all")):
    """Get overview stats for the main dashboard."""
    df = get_price_df()
    days = PERIOD_DAYS.get(period)
    cutoff = period_cutoff(period)

    if cutoff is not None:
        recent = df[df["date"] >= cutoff]
        prev_month = df[
            (df["date"] >= pd.Timestamp(date.today() - timedelta(days=days * 2))) &
            (df["date"] < cutoff)
        ]
    else:
        mid = df["date"].median()
        recent = df[df["date"] >= mid]
        prev_month = df[df["date"] < mid]

    # Use actual data stats
    actual_states = sorted(df["state"].unique().tolist()) if not df.empty else list(STATES)
    actual_commodities = sorted(df["commodity"].unique().tolist()) if not df.empty else list(ALL_COMMODITIES.keys())
    date_from = str(df["date"].min().date()) if not df.empty else "2025-01-01"
    date_to   = str(df["date"].max().date()) if not df.empty else str(date.today())
    unique_markets = int(df["market"].nunique()) if "market" in df.columns and not df.empty else 0

    # Top movers — from actual commodity list
    movers = []
    for commodity in actual_commodities:
        curr = recent[recent["commodity"] == commodity]["modal_price"].mean()
        prev = prev_month[prev_month["commodity"] == commodity]["modal_price"].mean()
        if not pd.isna(curr) and not pd.isna(prev) and prev > 0:
            change = (curr - prev) / prev * 100
            movers.append({"commodity": commodity, "change_pct": round(float(change), 2), "current_price": round(float(curr), 2)})

    movers.sort(key=lambda x: abs(x["change_pct"]), reverse=True)

    return {
        "period": period,
        "summary": {
            "total_states": len(actual_states),
            "total_commodities": len(actual_commodities),
            "unique_markets": unique_markets,
            "data_period": f"{date_from} to {date_to}",
            "last_updated": date_to,
            "data_source": _data_source,
            "is_real_data": _is_real_source(),
        },
        "top_movers": movers[:8],
        "data_sources": [
            {"name": "Agmarknet (Wholesale)",
             "note": f"{len(df):,} records | {unique_markets} mandis | Wholesale mandi prices"},
            {"name": "DoCA (Retail Prices)",
             "note": "Retail prices at fcainfoweb.nic.in"},
            {"name": "data.gov.in",
             "note": "Horticulture area, production and yield datasets"},
            {"name": "e-NAM",
             "note": "National Agriculture Market trade data"},
        ]
    }
