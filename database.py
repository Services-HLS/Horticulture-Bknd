from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import Column, String, Float, Integer, Date, DateTime, Text
from datetime import datetime
import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./horticulture.db")

engine = create_async_engine(DATABASE_URL, echo=False)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class CropPrice(Base):
    __tablename__ = "crop_prices"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(Date, nullable=False, index=True)
    state = Column(String(50), nullable=False, index=True)
    district = Column(String(100))
    market = Column(String(150))
    commodity = Column(String(100), nullable=False, index=True)
    variety = Column(String(100))
    grade = Column(String(50))
    min_price = Column(Float)
    max_price = Column(Float)
    modal_price = Column(Float, nullable=False)
    unit = Column(String(20), default="Quintal")
    source = Column(String(50))
    created_at = Column(DateTime, default=datetime.utcnow)


class CropProduction(Base):
    __tablename__ = "crop_production"

    id = Column(Integer, primary_key=True, autoincrement=True)
    year = Column(Integer, nullable=False, index=True)
    state = Column(String(50), nullable=False, index=True)
    commodity = Column(String(100), nullable=False, index=True)
    area_ha = Column(Float)
    production_mt = Column(Float)
    yield_kg_ha = Column(Float)
    source = Column(String(50))
    created_at = Column(DateTime, default=datetime.utcnow)


class AIInsight(Base):
    __tablename__ = "ai_insights"

    id = Column(Integer, primary_key=True, autoincrement=True)
    insight_type = Column(String(50))
    commodity = Column(String(100))
    state = Column(String(50))
    content = Column(Text)
    generated_at = Column(DateTime, default=datetime.utcnow)


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db():
    async with AsyncSessionLocal() as session:
        yield session
