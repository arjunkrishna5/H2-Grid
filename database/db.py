# H2-Grid India: Subphase 6.2 — SQLite Embedded Persistence & Query Engine
# Initializes the local SQLite database with foreign-key enforcement and WAL concurrency.
# Seeds benchmark Indian hubs and provides clean CRUD helpers for FastAPI endpoints.
# Postgres-ready via SQLAlchemy connection string override (H2GRID_DATABASE_URL).

import os
from pathlib import Path
from typing import Dict, Generator, List, Optional

from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from database.models import Base, ForecastRun, Hub, LcohRun
from src.data.download_hubs import BENCHMARK_HUBS

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "h2grid.db"
DATABASE_URL = os.environ.get("H2GRID_DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, echo=False, future=True)


if DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, _connection_record):
        """Enables SQLite foreign keys and Write-Ahead Logging for fast concurrent reads."""
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency generator yielding a scoped SQLAlchemy database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def seed_benchmark_hubs(db: Session) -> int:
    """Inserts the 4 designated Indian Green Hydrogen benchmark hubs if not already present."""
    inserted = 0
    for hub_id, meta in BENCHMARK_HUBS.items():
        existing = db.get(Hub, hub_id)
        if existing is None:
            db.add(
                Hub(
                    hub_id=hub_id,
                    name=meta["name"],
                    latitude=meta["latitude"],
                    longitude=meta["longitude"],
                    climate_zone=meta["climate_zone"],
                    description=meta.get("description"),
                    pv_capacity_mw=10.0,
                    is_preset=True,
                )
            )
            inserted += 1
    if inserted > 0:
        db.commit()
    return inserted


def init_db() -> None:
    """Creates all SQL tables and ensures preset Indian benchmark hubs are seeded."""
    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        seed_benchmark_hubs(db)


def list_hubs(db: Session) -> List[Hub]:
    """Returns all registered renewable hubs ordered alphabetically."""
    return list(db.scalars(select(Hub).order_by(Hub.hub_id)).all())


def get_hub(db: Session, hub_id: str) -> Optional[Hub]:
    """Retrieves a single preset hub by identifier."""
    return db.get(Hub, hub_id.lower().strip())


def save_forecast_run(
    db: Session,
    latitude: float,
    longitude: float,
    model_tier: str,
    horizon_hours: int,
    p50_series: list,
    h2_yield_kg_day: float,
    pv_energy_mwh_day: float = 0.0,
    hub_id: Optional[str] = None,
    location_label: Optional[str] = None,
    p10_series: Optional[list] = None,
    p90_series: Optional[list] = None,
    cache_hit: bool = False,
) -> ForecastRun:
    """Persists a completed forecast simulation run to SQLite."""
    run = ForecastRun(
        hub_id=hub_id,
        latitude=latitude,
        longitude=longitude,
        location_label=location_label,
        model_tier=model_tier,
        horizon_hours=horizon_hours,
        p10_series_json=p10_series,
        p50_series_json=p50_series,
        p90_series_json=p90_series,
        h2_yield_kg_day=h2_yield_kg_day,
        pv_energy_mwh_day=pv_energy_mwh_day,
        cache_hit=cache_hit,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def list_forecast_runs(db: Session, limit: int = 20) -> List[ForecastRun]:
    """Returns recent forecast runs ordered newest first."""
    stmt = select(ForecastRun).order_by(ForecastRun.created_at.desc(), ForecastRun.run_id.desc()).limit(limit)
    return list(db.scalars(stmt).all())


def save_lcoh_run(
    db: Session,
    capex_assumptions: dict,
    opex_assumptions: dict,
    discount_rate: float,
    lcoh_p10_inr_kg: float,
    lcoh_p50_inr_kg: float,
    lcoh_p90_inr_kg: float,
    run_id: Optional[int] = None,
    hub_id: Optional[str] = None,
    operation_mode: str = "Hybrid Solar + Open-Access RE",
    grid_tariff_inr_kwh: float = 4.0,
    water_cost_inr_liter: float = 0.10,
    mc_iterations: int = 1500,
    co2_avoided_tonnes_yr: float = 0.0,
) -> LcohRun:
    """Persists a completed Monte Carlo LCOH evaluation run to SQLite."""
    lcoh_run = LcohRun(
        run_id=run_id,
        hub_id=hub_id,
        operation_mode=operation_mode,
        capex_assumptions_json=capex_assumptions,
        opex_assumptions_json=opex_assumptions,
        discount_rate=discount_rate,
        grid_tariff_inr_kwh=grid_tariff_inr_kwh,
        water_cost_inr_liter=water_cost_inr_liter,
        mc_iterations=mc_iterations,
        lcoh_p10_inr_kg=lcoh_p10_inr_kg,
        lcoh_p50_inr_kg=lcoh_p50_inr_kg,
        lcoh_p90_inr_kg=lcoh_p90_inr_kg,
        co2_avoided_tonnes_yr=co2_avoided_tonnes_yr,
    )
    db.add(lcoh_run)
    db.commit()
    db.refresh(lcoh_run)
    return lcoh_run


def list_lcoh_runs(db: Session, limit: int = 20) -> List[LcohRun]:
    """Returns recent LCOH simulation runs ordered newest first."""
    stmt = select(LcohRun).order_by(LcohRun.created_at.desc(), LcohRun.lcoh_run_id.desc()).limit(limit)
    return list(db.scalars(stmt).all())


def get_database_stats(db: Session) -> Dict[str, int]:
    """Returns table row counts for health checks and system audits."""
    return {
        "hubs_count": len(db.scalars(select(Hub.hub_id)).all()),
        "forecast_runs_count": len(db.scalars(select(ForecastRun.run_id)).all()),
        "lcoh_runs_count": len(db.scalars(select(LcohRun.lcoh_run_id)).all()),
    }


if __name__ == "__main__":
    print("=" * 80)
    print("H2-Grid India: Subphases 6.1 & 6.2 Verification - SQLite Persistence")
    print("=" * 80)

    init_db()
    print(f"[OK] SQLite database initialized at: {DEFAULT_DB_PATH}")

    with SessionLocal() as session:
        hubs = list_hubs(session)
        print(f"[OK] Seeded {len(hubs)} benchmark hubs:")
        for h in hubs:
            print(f"     * {h.hub_id:<15} | {h.name:<28} | ({h.latitude:.2f}N, {h.longitude:.2f}E) | {h.climate_zone}")
        assert len(hubs) == 4, f"Expected 4 hubs, got {len(hubs)}"

        # Smoke-test insert + read + delete cleanup for ForecastRun & LcohRun
        test_f = save_forecast_run(
            session,
            hub_id="bhadla",
            latitude=27.53,
            longitude=71.91,
            location_label="Bhadla Smoke Test",
            model_tier="quantile",
            horizon_hours=24,
            p50_series=[0.0, 120.5, 540.2],
            h2_yield_kg_day=545.9,
            pv_energy_mwh_day=34.2,
            cache_hit=False,
        )
        test_l = save_lcoh_run(
            session,
            run_id=test_f.run_id,
            hub_id="bhadla",
            capex_assumptions={"elec_usd_kw": 700, "pv_inr_kw": 42000},
            opex_assumptions={"elec_om_frac": 0.035, "pv_om_frac": 0.015},
            discount_rate=0.085,
            lcoh_p10_inr_kg=314.9,
            lcoh_p50_inr_kg=334.4,
            lcoh_p90_inr_kg=354.6,
            co2_avoided_tonnes_yr=8307.0,
        )
        assert test_l.forecast_run.hub_id == "bhadla"
        print(f"[OK] Verified relational link: LcohRun #{test_l.lcoh_run_id} -> ForecastRun #{test_f.run_id} -> Hub 'bhadla'")

        # Clean up smoke-test rows so DB starts pristine with 4 seeded hubs
        session.delete(test_f)
        session.commit()
        stats = get_database_stats(session)
        print(f"[OK] Post-cleanup DB stats: {stats}")
        assert stats["hubs_count"] == 4 and stats["forecast_runs_count"] == 0 and stats["lcoh_runs_count"] == 0

    print("\n[SUCCESS] Subphases 6.1 & 6.2 passed cleanly!")
