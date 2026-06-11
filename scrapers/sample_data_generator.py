"""
Sample data generator for demo/testing when live scraping is unavailable.
Generates realistic 5-year historical crop price and production data.
"""

import pandas as pd
import numpy as np
from datetime import date, timedelta
import random

np.random.seed(42)
random.seed(42)

STATES = [
    "Karnataka", "Tamil Nadu", "Maharashtra", "Telangana",
    "Gujarat", "Rajasthan", "Madhya Pradesh", "Uttar Pradesh",
    "Punjab", "Haryana", "West Bengal", "Kerala",
    "Odisha", "Bihar"
]

VEGETABLES = {
    "Tomato":       {"base": 1800, "volatility": 0.45, "seasonal_peak": [6, 7, 8]},
    "Onion":        {"base": 2200, "volatility": 0.50, "seasonal_peak": [10, 11, 12]},
    "Potato":       {"base": 1200, "volatility": 0.30, "seasonal_peak": [1, 2, 3]},
    "Brinjal":      {"base": 1500, "volatility": 0.35, "seasonal_peak": [3, 4, 5]},
    "Cabbage":      {"base": 800,  "volatility": 0.30, "seasonal_peak": [12, 1, 2]},
    "Cauliflower":  {"base": 1100, "volatility": 0.35, "seasonal_peak": [11, 12, 1]},
    "Capsicum":     {"base": 3200, "volatility": 0.40, "seasonal_peak": [9, 10, 11]},
    "Chilli":       {"base": 5500, "volatility": 0.55, "seasonal_peak": [2, 3, 4]},
    "Lady Finger":  {"base": 2500, "volatility": 0.40, "seasonal_peak": [6, 7, 8]},
    "Beans":        {"base": 2800, "volatility": 0.35, "seasonal_peak": [11, 12, 1]},
}

FRUITS = {
    "Banana":       {"base": 1800, "volatility": 0.25, "seasonal_peak": [3, 4, 5]},
    "Mango":        {"base": 5500, "volatility": 0.50, "seasonal_peak": [4, 5, 6]},
    "Grapes":       {"base": 4200, "volatility": 0.40, "seasonal_peak": [2, 3, 4]},
    "Pomegranate":  {"base": 7500, "volatility": 0.35, "seasonal_peak": [9, 10, 11]},
    "Guava":        {"base": 2200, "volatility": 0.30, "seasonal_peak": [10, 11, 12]},
    "Papaya":       {"base": 1500, "volatility": 0.30, "seasonal_peak": [5, 6, 7]},
    "Watermelon":   {"base": 600,  "volatility": 0.35, "seasonal_peak": [4, 5, 6]},
}

SPICES = {
    "Garlic":       {"base": 8000, "volatility": 0.60, "seasonal_peak": [3, 4, 5]},
    "Ginger":       {"base": 6500, "volatility": 0.55, "seasonal_peak": [11, 12, 1]},
    "Turmeric":     {"base": 7200, "volatility": 0.45, "seasonal_peak": [3, 4, 5]},
}

ALL_COMMODITIES = {**VEGETABLES, **FRUITS, **SPICES}

STATE_MULTIPLIERS = {
    "Karnataka": 1.05, "Tamil Nadu": 1.08, "Maharashtra": 1.12,
    "Telangana": 0.98, "Gujarat": 1.03, "Rajasthan": 0.95,
    "Madhya Pradesh": 0.93, "Uttar Pradesh": 0.90,
    "Punjab": 0.97, "Haryana": 0.96, "West Bengal": 1.02,
    "Kerala": 1.15, "Odisha": 0.88, "Bihar": 0.87
}

MARKETS = {
    "Karnataka": ["Bangalore (APMC)", "Mysore", "Hubli", "Belgaum"],
    "Tamil Nadu": ["Chennai Koyambedu", "Coimbatore", "Madurai", "Salem"],
    "Maharashtra": ["Mumbai (APMC Vashi)", "Pune", "Nashik", "Nagpur"],
    "Telangana": ["Hyderabad Bowenpally", "Warangal", "Nizamabad"],
    "Gujarat": ["Ahmedabad", "Surat", "Rajkot", "Vadodara"],
    "Rajasthan": ["Jaipur", "Jodhpur", "Kota", "Ajmer"],
    "Madhya Pradesh": ["Indore", "Bhopal", "Gwalior", "Jabalpur"],
    "Uttar Pradesh": ["Lucknow", "Agra", "Varanasi", "Kanpur"],
    "Punjab": ["Amritsar", "Ludhiana", "Jalandhar"],
    "Haryana": ["Gurgaon", "Faridabad", "Ambala"],
    "West Bengal": ["Kolkata (Koley)", "Howrah", "Asansol"],
    "Kerala": ["Ernakulam", "Thiruvananthapuram", "Kozhikode"],
    "Odisha": ["Bhubaneswar", "Cuttack", "Berhampur"],
    "Bihar": ["Patna", "Gaya", "Muzaffarpur"]
}


def generate_price_series(
    commodity: str,
    state: str,
    start_date: date,
    end_date: date,
    trend_pct: float = 0.07
) -> pd.DataFrame:
    """Generate realistic price time series with seasonality, trend, and volatility."""
    info = ALL_COMMODITIES.get(commodity, {"base": 2000, "volatility": 0.35, "seasonal_peak": [6]})
    base_price = info["base"] * STATE_MULTIPLIERS.get(state, 1.0)
    volatility = info["volatility"]
    peak_months = info["seasonal_peak"]

    dates = pd.date_range(start=start_date, end=end_date, freq="W")  # weekly
    records = []

    for i, dt in enumerate(dates):
        # Long-term trend (inflation ~7% per year)
        years_elapsed = i / 52.0
        trend_factor = (1 + trend_pct) ** years_elapsed

        # Seasonality
        month = dt.month
        if month in peak_months:
            season_factor = 1.0 + random.uniform(0.1, 0.3)
        elif month in [(m % 12) + 1 for m in [m - 3 for m in peak_months]]:
            season_factor = 1.0 - random.uniform(0.05, 0.15)
        else:
            season_factor = random.uniform(0.9, 1.1)

        # Random shock (drought, flood, bumper crop)
        shock = 1.0
        if random.random() < 0.03:
            shock = random.uniform(0.5, 2.0)

        # Random noise
        noise = np.random.normal(1.0, volatility * 0.3)

        modal_price = base_price * trend_factor * season_factor * shock * noise
        modal_price = max(modal_price, base_price * 0.2)

        min_price = modal_price * random.uniform(0.80, 0.95)
        max_price = modal_price * random.uniform(1.05, 1.25)

        markets = MARKETS.get(state, ["Main Market"])
        market = random.choice(markets)

        records.append({
            "date": dt.date(),
            "state": state,
            "district": market.split("(")[0].strip(),
            "market": market,
            "commodity": commodity,
            "variety": "Mixed",
            "min_price": round(min_price, 2),
            "max_price": round(max_price, 2),
            "modal_price": round(modal_price, 2),
            "unit": "Quintal",
            "source": "sample_data"
        })

    return pd.DataFrame(records)


def generate_all_price_data(years: int = 5) -> pd.DataFrame:
    """Generate price data for all commodities and states for given years."""
    end_date = date.today()
    start_date = date(end_date.year - years, end_date.month, 1)

    all_dfs = []
    for commodity in ALL_COMMODITIES:
        for state in STATES:
            df = generate_price_series(commodity, state, start_date, end_date)
            all_dfs.append(df)

    return pd.concat(all_dfs, ignore_index=True)


def generate_production_data(years: int = 5) -> pd.DataFrame:
    """Generate area and production data for states and commodities."""
    records = []
    end_year = date.today().year
    start_year = end_year - years

    PROD_BASE = {
        "Tomato": {"area": 120000, "yield_base": 25000},
        "Onion":  {"area": 180000, "yield_base": 18000},
        "Potato": {"area": 200000, "yield_base": 22000},
        "Brinjal": {"area": 80000, "yield_base": 18000},
        "Cabbage": {"area": 40000, "yield_base": 30000},
        "Cauliflower": {"area": 45000, "yield_base": 28000},
        "Chilli": {"area": 90000, "yield_base": 8000},
        "Banana": {"area": 150000, "yield_base": 35000},
        "Mango":  {"area": 250000, "yield_base": 9000},
        "Grapes": {"area": 50000, "yield_base": 20000},
        "Pomegranate": {"area": 60000, "yield_base": 12000},
        "Garlic": {"area": 70000, "yield_base": 7000},
        "Ginger": {"area": 35000, "yield_base": 18000},
        "Turmeric": {"area": 55000, "yield_base": 8000},
    }

    STATE_PROD_SHARE = {
        "Karnataka": 0.10, "Tamil Nadu": 0.09, "Maharashtra": 0.14,
        "Telangana": 0.06, "Gujarat": 0.08, "Rajasthan": 0.07,
        "Madhya Pradesh": 0.07, "Uttar Pradesh": 0.12,
        "Punjab": 0.05, "Haryana": 0.05, "West Bengal": 0.08,
        "Kerala": 0.04, "Odisha": 0.03, "Bihar": 0.08
    }

    for year in range(start_year, end_year + 1):
        for commodity, base in PROD_BASE.items():
            for state, share in STATE_PROD_SHARE.items():
                years_growth = year - start_year
                growth = (1.03) ** years_growth

                area = base["area"] * share * growth * np.random.uniform(0.9, 1.1)
                yield_val = base["yield_base"] * growth * np.random.uniform(0.85, 1.15)
                production = area * yield_val / 1000  # in MT

                records.append({
                    "year": year,
                    "state": state,
                    "commodity": commodity,
                    "area_ha": round(area, 0),
                    "production_mt": round(production, 0),
                    "yield_kg_ha": round(yield_val, 0),
                    "source": "sample_data"
                })

    return pd.DataFrame(records)
