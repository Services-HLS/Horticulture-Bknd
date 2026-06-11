"""
Gemini AI integration for crop analytics summaries and voice interaction.
Uses Google Gemini 2.0 Flash (new google.genai SDK).
"""

import os
import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
_client = None


def init_gemini():
    global _client
    if not GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY not set — AI features will return placeholder text")
        return
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        _client = genai.GenerativeModel("gemini-2.0-flash")
        logger.info("Gemini AI initialised (google.generativeai)")
    except Exception as e:
        logger.warning("Gemini init failed: %s", e)
        _client = None


def _generate(prompt: str, model: str = "gemini-2.0-flash") -> Optional[str]:
    """Call Gemini and return text, or None on error / no key."""
    if not GEMINI_API_KEY or _client is None:
        return None
    try:
        response = _client.generate_content(prompt)
        return response.text
    except Exception as e:
        logger.error("Gemini generate error: %s", e)
        return None


async def generate_crop_summary(
    commodity: str,
    price_data: dict,
    forecast_data: dict,
    profitability: list,
    target_audience: str = "AP State Horticulture Department"
) -> str:
    """Generate an AI summary of crop analytics for the target audience."""
    prompt = f"""
You are an expert agricultural data analyst presenting to the {target_audience}.
Andhra Pradesh is NOT included in this data — you are comparing other Indian states.

COMMODITY: {commodity}

PRICE STATISTICS (last 12 months):
- Current average price: ₹{price_data.get('current_avg', 'N/A')} per quintal
- Year-over-year change: {price_data.get('yoy_change', 'N/A')}%
- Price volatility: {price_data.get('volatility', 'N/A')}%
- Overall trend: {price_data.get('trend', 'N/A')}

6-MONTH PRICE FORECAST:
- Expected 3-month price: ₹{forecast_data.get('forecast_3m', 'N/A')} per quintal
- Expected 6-month price: ₹{forecast_data.get('forecast_6m', 'N/A')} per quintal
- Expected 3-month change: {forecast_data.get('change_3m', 'N/A')}%

TOP PROFITABLE STATES (excluding AP):
{json.dumps(profitability[:5], indent=2)}

Please provide a structured analytical summary covering:
1. Market Overview (2-3 sentences)
2. Price Trend Analysis — what's driving prices up or down
3. Best Performing States for this commodity and WHY
4. Can AP expect price reduction? Reasoning based on data
5. Profitability Assessment — which state model can AP learn from
6. 6-Month Outlook — key risks and opportunities
7. Strategic Recommendation for AP Horticulture Department

Use clear, professional language. Include specific numbers. Keep it under 400 words.
Format with proper sections using markdown headings.
"""
    result = _generate(prompt)
    if result:
        return result
    return _placeholder_summary(commodity, price_data, forecast_data, profitability)


async def generate_voice_response(user_query: str, context_data: dict) -> str:
    """Generate a conversational voice response to user queries about crop data."""
    prompt = f"""
You are a friendly agricultural data assistant speaking to officers of the AP State Horticulture Department.
Answer in a clear, concise, conversational tone suitable for voice output (no markdown, no bullet symbols).
Keep responses under 100 words.

User asked: "{user_query}"

Available data context:
{json.dumps(context_data, indent=2, default=str)[:2000]}

Provide a helpful, data-driven answer. If asking about profitability, price trends, or forecasts, use the numbers provided.
"""
    result = _generate(prompt)
    if result:
        return result
    return f"I don't have AI configured right now, but I can see the data shows {context_data.get('summary', 'various trends')} for the crops you asked about."


async def generate_market_alert(commodity: str, price_change_pct: float, state: str) -> str:
    """Generate a short market alert message."""
    direction = "surged" if price_change_pct > 0 else "dropped"
    magnitude = "significantly" if abs(price_change_pct) > 20 else "moderately"

    prompt = f"""
Write a brief market alert (2 sentences max) for AP Horticulture Department:
- Commodity: {commodity}
- State: {state}
- Price change: {price_change_pct:+.1f}% recently
Mention likely cause and action recommendation. Be direct and factual.
"""
    result = _generate(prompt)
    if result:
        return result
    return f"Alert: {commodity} prices in {state} have {direction} {magnitude} by {abs(price_change_pct):.1f}% recently."


async def answer_query(query: str, data_context: dict) -> str:
    """General-purpose Q&A for crop data questions."""
    prompt = f"""
You are an expert crop market analyst for the India Horticulture Intelligence Platform.
The target audience is AP State Horticulture Department officers.
Data excludes Andhra Pradesh (they have their own data).

User Question: {query}

Data Context:
{json.dumps(data_context, default=str, indent=2)[:3000]}

Answer with specific data points, trends, and actionable insights.
Use INR for prices (per quintal unless specified).
Keep response under 200 words and use plain paragraph text.
"""
    result = _generate(prompt, model="gemini-2.0-flash")
    if result:
        return result
    return "AI assistant not configured. Please add your GEMINI_API_KEY to the .env file."


def _placeholder_summary(commodity, price_data, forecast_data, profitability) -> str:
    top_state = profitability[0]["state"] if profitability else "N/A"
    top_score = profitability[0]["profitability_score"] if profitability else "N/A"
    return f"""
## {commodity} Market Analysis Summary

**Market Overview**
{commodity} prices are currently averaging ₹{price_data.get('current_avg', 'N/A')} per quintal across surveyed states,
with a year-over-year change of {price_data.get('yoy_change', 'N/A')}%. Overall market trend is **{price_data.get('trend', 'STABLE')}**.

**Best Performing State**
{top_state} leads with a profitability score of {top_score}/100, driven by favorable
market demand and lower production costs relative to average prices.

**6-Month Forecast**
Prices are expected to reach approximately ₹{forecast_data.get('forecast_6m', 'N/A')} per quintal
within 6 months (change of {forecast_data.get('change_6m', 'N/A')}%).

**Strategic Recommendation**
AP Horticulture Department should benchmark against {top_state}'s supply chain
and market linkage practices to improve farmer income realization.

*Note: Add GEMINI_API_KEY to backend/.env to enable full AI-powered analysis.*
"""
