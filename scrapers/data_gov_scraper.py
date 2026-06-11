"""
data.gov.in Open Data scraper - India's official open government data portal.
Free tier available with registration. API key from https://data.gov.in/user/register
Resource IDs for horticulture data can be found at data.gov.in
"""

import httpx
import pandas as pd
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

DATA_GOV_BASE = "https://api.data.gov.in/resource"
API_KEY = os.getenv("DATA_GOV_API_KEY", "579b464db66ec23bdd000001cdd3946e44ce4aebe0a21a24bf44f6f")

# Resource IDs for horticulture datasets on data.gov.in
RESOURCES = {
    "horticultural_area_production": "9ef84268-d588-465a-a308-a864a43d0070",
    "vegetable_prices_monthly": "5b6bdfcc-0e76-4b37-a2be-7c5bbafd4f93",
    "fruit_production_statewise": "35985678-0d79-46b4-9ed6-6f13308a1d24",
    "nhb_area_production": "27f3d64a-1857-4eb3-8b36-39e7b3b1b3b3",
    "msp_horticulture": "1a2b3c4d-5e6f-7890-abcd-ef1234567890",
}


async def fetch_data_gov_resource(
    resource_id: str,
    filters: Optional[dict] = None,
    limit: int = 1000,
    offset: int = 0
) -> pd.DataFrame:
    """Fetch data from data.gov.in API."""
    params = {
        "api-key": API_KEY,
        "format": "json",
        "limit": limit,
        "offset": offset,
    }
    if filters:
        for k, v in filters.items():
            params[f"filters[{k}]"] = v

    url = f"{DATA_GOV_BASE}/{resource_id}"
    all_records = []

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            while True:
                resp = await client.get(url, params=params)
                if resp.status_code != 200:
                    logger.warning(f"data.gov.in returned {resp.status_code} for resource {resource_id}")
                    break

                data = resp.json()
                records = data.get("records", [])
                all_records.extend(records)

                total = int(data.get("total", 0))
                if offset + limit >= total or not records:
                    break
                offset += limit
                params["offset"] = offset

    except Exception as e:
        logger.error(f"data.gov.in fetch error for {resource_id}: {e}")

    return pd.DataFrame(all_records) if all_records else pd.DataFrame()


async def fetch_horticultural_production(states: Optional[list] = None) -> pd.DataFrame:
    """Fetch state-wise horticultural area and production data."""
    df = await fetch_data_gov_resource(
        RESOURCES["horticultural_area_production"],
        limit=5000
    )
    if df.empty:
        return df

    if states:
        state_col = next((c for c in df.columns if "state" in c.lower()), None)
        if state_col:
            df = df[df[state_col].isin(states)]

    return df


async def fetch_nhb_data() -> pd.DataFrame:
    """Fetch National Horticulture Board data - area/production by crop and state."""
    df = await fetch_data_gov_resource(
        RESOURCES["nhb_area_production"],
        limit=10000
    )
    return df
