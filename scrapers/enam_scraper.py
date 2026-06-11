"""
e-NAM (National Agriculture Market) scraper - enam.gov.in
Free public data. API available via registration with SFAC/e-NAM portal.
Registration: https://enam.gov.in/web/
"""

import httpx
import pandas as pd
import logging
import os
from datetime import date, timedelta

logger = logging.getLogger(__name__)

ENAM_BASE = "https://enam.gov.in/web"
ENAM_API_KEY = os.getenv("ENAM_API_KEY", "")

# States with e-NAM markets (excluding AP)
ENAM_STATES = [
    "Karnataka", "Tamil Nadu", "Maharashtra", "Telangana",
    "Gujarat", "Rajasthan", "Madhya Pradesh", "Uttar Pradesh",
    "Punjab", "Haryana", "West Bengal"
]


async def fetch_enam_trade_data(
    commodity: str,
    state: str,
    from_date: date,
    to_date: date
) -> pd.DataFrame:
    """
    Fetch trade data from e-NAM.
    Note: Full API requires registration with e-NAM portal.
    Public dashboard data is accessible without key.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://enam.gov.in/web/",
    }

    # e-NAM API endpoint for daily price data
    url = f"{ENAM_BASE}/dashboard_data_api"
    params = {
        "language": "en",
        "stateName": state,
        "commodityName": commodity,
        "fromDate": from_date.strftime("%d-%m-%Y"),
        "toDate": to_date.strftime("%d-%m-%Y"),
    }
    if ENAM_API_KEY:
        params["api_key"] = ENAM_API_KEY

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url, params=params, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                records = data.get("data", [])
                if records:
                    df = pd.DataFrame(records)
                    df["source"] = "enam"
                    df["state"] = state
                    return df
    except Exception as e:
        logger.error(f"e-NAM fetch error: {e}")

    return pd.DataFrame()


async def fetch_enam_summary_stats() -> pd.DataFrame:
    """Fetch e-NAM summary/aggregated statistics from public dashboard."""
    url = f"{ENAM_BASE}/api/tradeDataReport"
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url, headers=headers)
            if resp.status_code == 200:
                return pd.DataFrame(resp.json().get("data", []))
    except Exception as e:
        logger.error(f"e-NAM summary fetch error: {e}")

    return pd.DataFrame()
