"""
India Horticulture Analytics Platform - Backend API
Serves crop price, production, forecasting, and AI analytics data.
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import logging
import os
from dotenv import load_dotenv

load_dotenv()

from database import init_db
from api.routes import router
from api.gemini_ai import init_gemini

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Horticulture Analytics Platform...")
    await init_db()
    init_gemini()
    # Data loads lazily on first API request (avoids OOM on Render 512MB at startup)
    if os.getenv("WARM_CACHE_ON_STARTUP", "").lower() in ("1", "true", "yes"):
        from api.routes import get_price_df, get_monthly_supply_df
        get_price_df()
        get_monthly_supply_df()
        logger.info("Data cache warmed up.")
    else:
        logger.info("API ready — price data will load on first request.")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="India Horticulture Analytics API",
    description="Crop price trends, forecasting, and AI analytics for AP Horticulture Department",
    version="1.0.0",
    lifespan=lifespan,
)

CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check backend logs."},
    )


@app.get("/")
async def root():
    return {
        "service": "India Horticulture Analytics Platform",
        "version": "1.0.0",
        "docs": "/docs",
        "api_base": "/api/v1"
    }
