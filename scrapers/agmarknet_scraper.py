"""
Agmarknet (agmarknet.gov.in) scraper for commodity price data.
Free data portal - no API key required, public data.
"""

import httpx
import pandas as pd
from datetime import date, timedelta
from typing import Optional
import logging
import asyncio
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

AGMARKNET_BASE = "https://agmarknet.gov.in"

# States to fetch (excluding Andhra Pradesh)
TARGET_STATES = [
    "Karnataka", "Tamil Nadu", "Maharashtra", "Telangana",
    "Gujarat", "Rajasthan", "Madhya Pradesh", "Uttar Pradesh",
    "Punjab", "Haryana", "West Bengal", "Kerala",
    "Odisha", "Bihar", "Jharkhand", "Himachal Pradesh"
]

# Horticulture commodities of interest
HORTICULTURE_COMMODITIES = [
    "Tomato", "Onion", "Potato", "Brinjal", "Cabbage", "Cauliflower",
    "Capsicum", "Chilli", "Cucumber", "Lady Finger", "Bitter Gourd",
    "Bottle Gourd", "Beans", "Peas", "Spinach", "Coriander",
    "Banana", "Mango", "Grapes", "Apple", "Orange", "Pomegranate",
    "Guava", "Papaya", "Watermelon", "Muskmelon", "Pineapple",
    "Garlic", "Ginger", "Turmeric"
]

STATE_CODE_MAP = {
    "Karnataka": "KAR",
    "Tamil Nadu": "TN",
    "Maharashtra": "MH",
    "Telangana": "TS",
    "Gujarat": "GUJ",
    "Rajasthan": "RAJ",
    "Madhya Pradesh": "MP",
    "Uttar Pradesh": "UP",
    "Punjab": "PB",
    "Haryana": "HR",
    "West Bengal": "WB",
    "Kerala": "KER",
    "Odisha": "ORI",
    "Bihar": "BIH",
    "Jharkhand": "JH",
    "Himachal Pradesh": "HP"
}


async def fetch_agmarknet_prices(
    commodity: str,
    state: str,
    from_date: date,
    to_date: date
) -> list[dict]:
    """Fetch price data from Agmarknet for a commodity/state/date range."""
    results = []

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": AGMARKNET_BASE,
    }

    # Agmarknet search URL
    url = f"{AGMARKNET_BASE}/SearchCmmMkt.aspx"
    params = {
        "cmo": commodity,
        "veg": "0",
        "str": state,
        "dFrom": from_date.strftime("%d-%b-%Y"),
        "dTo": to_date.strftime("%d-%b-%Y"),
    }

    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            resp = await client.get(url, params=params, headers=headers)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "lxml")
                table = soup.find("table", {"class": "tableagmark_new"})
                if table:
                    rows = table.find_all("tr")[1:]  # skip header
                    for row in rows:
                        cols = row.find_all("td")
                        if len(cols) >= 8:
                            try:
                                results.append({
                                    "date": cols[0].text.strip(),
                                    "state": state,
                                    "district": cols[1].text.strip(),
                                    "market": cols[2].text.strip(),
                                    "commodity": cols[3].text.strip() or commodity,
                                    "variety": cols[4].text.strip(),
                                    "min_price": float(cols[5].text.strip().replace(",", "") or 0),
                                    "max_price": float(cols[6].text.strip().replace(",", "") or 0),
                                    "modal_price": float(cols[7].text.strip().replace(",", "") or 0),
                                    "unit": "Quintal",
                                    "source": "agmarknet"
                                })
                            except (ValueError, IndexError):
                                continue
    except Exception as e:
        logger.error(f"Agmarknet fetch error for {commodity}/{state}: {e}")

    return results


async def fetch_bulk_data(
    from_date: Optional[date] = None,
    to_date: Optional[date] = None,
    commodities: Optional[list] = None,
    states: Optional[list] = None
) -> pd.DataFrame:
    """Fetch bulk data for multiple commodities and states."""
    if from_date is None:
        from_date = date.today() - timedelta(days=365)
    if to_date is None:
        to_date = date.today()
    if commodities is None:
        commodities = HORTICULTURE_COMMODITIES[:10]  # limit for demo
    if states is None:
        states = TARGET_STATES[:6]  # limit for demo

    all_records = []
    for commodity in commodities:
        for state in states:
            records = await fetch_agmarknet_prices(commodity, state, from_date, to_date)
            all_records.extend(records)
            await asyncio.sleep(0.5)  # polite scraping

    if not all_records:
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["date", "modal_price"])
    df = df[df["modal_price"] > 0]
    return df
