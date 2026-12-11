# H2-Grid India: Subphase 6.4 — FastAPI Monolith Application & REST Router
# Exposes /api/v1 endpoints for hubs, forecasts, custom map queries, LCOH, and run history.
# Configures CORS middleware for React + Vite and automatic Swagger UI docs at /docs.
# Initializes SQLite persistence cleanly on startup via FastAPI lifespan hooks.

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from database.db import get_db, get_database_stats, init_db
from src.api.cache import api_cache
from src.api.schemas import (
    CustomForecastRequest,
    ForecastResponse,
    HealthResponse,
    HubListResponse,
    ModelTierType,
    RunHistoryResponse,
    TechnoEconomicRequest,
    TechnoEconomicResponse,
)
from src.api.services import (
    get_benchmarks_service,
    get_hub_forecast_service,
    get_run_history_service,
    list_hubs_service,
    run_custom_coordinate_forecast_service,
    run_techno_economic_service,
)
from src.models.cross_val import HUBS


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initializes SQLite tables and seeds benchmark hubs on server boot."""
    init_db()
    yield


app = FastAPI(
    title="H2-Grid India API",
    description=(
        "Probabilistic Solar Forecasting, PEM Electrochemical Digital Twin, "
        "and Monte Carlo Green Hydrogen Siting & LCOH Engine."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# Enable CORS so React + Vite frontend (Phase 7) communicates seamlessly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root_redirect():
    """Redirects root browser visits straight to interactive Swagger UI docs."""
    return RedirectResponse(url="/docs")


@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)):
    """Returns live API health, SQLite table counts, and 24h TTL cache telemetry."""
    return HealthResponse(
        status="healthy",
        database=get_database_stats(db),
        cache=api_cache.stats(),
        available_hubs=HUBS,
    )


@app.get("/api/v1/hubs", response_model=HubListResponse, tags=["Hubs & Benchmarks"])
def get_all_hubs(db: Session = Depends(get_db)):
    """Lists India's 4 benchmark green hydrogen hubs with AI, H2 yield, and LCOH metrics."""
    return list_hubs_service(db)


@app.get("/api/v1/hubs/{hub_id}/forecast", response_model=ForecastResponse, tags=["Forecasting"])
def get_hub_forecast(
    hub_id: str,
    horizon: int = Query(default=24, description="Forecast window in hours (24, 48, 72, or 168)"),
    model_tier: ModelTierType = Query(default="quantile", description="Forecasting model tier"),
    pv_capacity_mw: float = Query(default=10.0, ge=0.5, le=500.0, description="PV & Electrolyzer plant size (MW)"),
    target_date: str = Query(default="2023-10-26", description="Calendar date inside test baseline (YYYY-MM-DD)"),
    db: Session = Depends(get_db),
):
    """
    Retrieves hourly P10/P50/P90 solar irradiance, PV power, PEM stack current,
    and green hydrogen production (kg/hr) for one of the 4 preset Indian hubs.
    """
    if horizon not in (24, 48, 72, 168):
        raise HTTPException(status_code=422, detail="horizon must be one of 24, 48, 72, or 168 hours.")
    try:
        return get_hub_forecast_service(
            db=db,
            hub_id=hub_id,
            horizon_hours=horizon,
            model_tier=model_tier,
            pv_capacity_mw=pv_capacity_mw,
            target_date=target_date,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v1/forecast/custom", response_model=ForecastResponse, tags=["Forecasting"])
def create_custom_forecast(
    request: CustomForecastRequest,
    db: Session = Depends(get_db),
):
    """
    Runs Pan-India custom coordinate forecasting for any point clicked on the Leaflet map.
    Combines local pvlib astronomy, live NASA telemetry (cached) or climate anchor fallback,
    trained forecasting models, and the Phase 4 PEM digital twin.
    """
    return run_custom_coordinate_forecast_service(db=db, req=request)


@app.post("/api/v1/techno-economic/simulate", response_model=TechnoEconomicResponse, tags=["Techno-Economics"])
def simulate_techno_economics(
    request: TechnoEconomicRequest,
    db: Session = Depends(get_db),
):
    """
    Executes stochastic Monte Carlo LCOH simulation (P10/P50/P90 INR/kg), Spearman sensitivity
    analysis, and NGHM policy benchmarking from interactive slider parameters.
    """
    return run_techno_economic_service(db=db, req=request)


@app.get("/api/v1/benchmarks", tags=["Hubs & Benchmarks"])
def get_compiled_benchmarks():
    """Returns comparative metrics from Phase 3 (AI), Phase 4 (Physics), and Phase 5 (Economics)."""
    return get_benchmarks_service()


@app.get("/api/v1/runs", response_model=RunHistoryResponse, tags=["History"])
def get_run_history(
    limit: int = Query(default=25, ge=1, le=200),
    db: Session = Depends(get_db),
):
    """Fetches recent forecast and LCOH simulation runs persisted in SQLite."""
    return get_run_history_service(db=db, limit=limit)
