# H2-Grid India: Subphase 6.1 — SQLAlchemy ORM Database Schema
# Defines Postgres-compatible relational tables for hubs, forecast_runs, and lcoh_runs.
# Links solar/hydrogen forecasts with downstream Monte Carlo LCOH financial evaluations.
# Zero-configuration SQLite persistence layer per Dossier v2 Section 9.3.

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utc_now() -> datetime:
    """Returns timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """SQLAlchemy 2.0 declarative base class."""
    pass


class Hub(Base):
    """Strategic Indian renewable & green hydrogen benchmark hub registry."""
    __tablename__ = "hubs"

    hub_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    climate_zone: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    pv_capacity_mw: Mapped[float] = mapped_column(Float, default=10.0, nullable=False)
    is_preset: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    forecast_runs: Mapped[List["ForecastRun"]] = relationship(
        back_populates="hub", cascade="all, delete-orphan"
    )


class ForecastRun(Base):
    """Persisted solar irradiance & PEM green hydrogen production forecast execution."""
    __tablename__ = "forecast_runs"

    run_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    hub_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("hubs.hub_id", ondelete="SET NULL"), nullable=True
    )
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    location_label: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    model_tier: Mapped[str] = mapped_column(String(32), nullable=False)
    horizon_hours: Mapped[int] = mapped_column(Integer, default=24, nullable=False)
    p10_series_json: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    p50_series_json: Mapped[list] = mapped_column(JSON, nullable=False)
    p90_series_json: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    h2_yield_kg_day: Mapped[float] = mapped_column(Float, nullable=False)
    pv_energy_mwh_day: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    hub: Mapped[Optional["Hub"]] = relationship(back_populates="forecast_runs")
    lcoh_runs: Mapped[List["LcohRun"]] = relationship(
        back_populates="forecast_run", cascade="all, delete-orphan"
    )


class LcohRun(Base):
    """Persisted Monte Carlo Levelized Cost of Hydrogen (LCOH) simulation run."""
    __tablename__ = "lcoh_runs"

    lcoh_run_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("forecast_runs.run_id", ondelete="SET NULL"), nullable=True
    )
    hub_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    operation_mode: Mapped[str] = mapped_column(
        String(64), default="Hybrid Solar + Open-Access RE", nullable=False
    )
    capex_assumptions_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    opex_assumptions_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    discount_rate: Mapped[float] = mapped_column(Float, nullable=False)
    grid_tariff_inr_kwh: Mapped[float] = mapped_column(Float, default=4.0, nullable=False)
    water_cost_inr_liter: Mapped[float] = mapped_column(Float, default=0.10, nullable=False)
    mc_iterations: Mapped[int] = mapped_column(Integer, default=1500, nullable=False)
    lcoh_p10_inr_kg: Mapped[float] = mapped_column(Float, nullable=False)
    lcoh_p50_inr_kg: Mapped[float] = mapped_column(Float, nullable=False)
    lcoh_p90_inr_kg: Mapped[float] = mapped_column(Float, nullable=False)
    co2_avoided_tonnes_yr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    source_citation: Mapped[str] = mapped_column(
        String(255),
        default="NGHM / Ulleberg-Marangio / India DISCOM Benchmarks (2026)",
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    forecast_run: Mapped[Optional["ForecastRun"]] = relationship(back_populates="lcoh_runs")
