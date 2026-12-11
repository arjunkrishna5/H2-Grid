# H2-Grid India: Subphase 6.5 — Pydantic v2 Validation & OpenAPI Contract Schemas
# Defines strict request/response models for hubs, forecasts, techno-economics, and history.
# Enforces physical coordinate bounds, valid model tiers, and clean Swagger UI examples.
# Shared contract linking FastAPI endpoints with the React + Leaflet frontend.

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


ModelTierType = Literal["quantile", "lightgbm", "bilstm", "sarima"]


class HealthResponse(BaseModel):
    """System health check combining database counts and cache hit-rate telemetry."""
    status: str
    database: Dict[str, int]
    cache: Dict[str, object]
    available_hubs: List[str]


class HubSummaryItem(BaseModel):
    """Summary profile combining AI benchmark, H2 yield, and LCOH metrics per hub."""
    hub_id: str
    name: str
    latitude: float
    longitude: float
    climate_zone: str
    description: Optional[str] = None
    pv_capacity_mw: float
    champion_model: str
    daytime_r2: float
    daytime_rmse_wm2: float
    h2_p50_tonnes_yr: float
    lcoh_p50_inr_kg: float
    prob_beat_current_bid_pct: float


class HubListResponse(BaseModel):
    """List of all designated Indian Green Hydrogen benchmark hubs."""
    total_hubs: int
    hubs: List[HubSummaryItem]


class HourlyForecastPoint(BaseModel):
    """Single hourly timestep combining solar irradiance, PV power, and PEM hydrogen yield."""
    timestamp: str
    ghi_p10_wm2: float
    ghi_p50_wm2: float
    ghi_p90_wm2: float
    temp_amb_c: float
    wind_speed_ms: float
    pv_power_kw: float
    electrolyzer_current_a: float
    h2_p10_kg_hr: float
    h2_p50_kg_hr: float
    h2_p90_kg_hr: float
    h2_baseline_flat_kg_hr: float


class ForecastResponse(BaseModel):
    """Complete forecast and electrochemical digital-twin output."""
    run_id: Optional[int] = None
    hub_id: Optional[str] = None
    location_label: str
    latitude: float
    longitude: float
    climate_zone: str
    nearest_anchor_hub: str
    weather_source: str
    spatial_caveat: Optional[str] = None
    model_tier: str
    horizon_hours: int
    pv_capacity_mw: float
    cache_hit: bool
    latency_ms: float
    h2_p10_kg_total: float
    h2_p50_kg_total: float
    h2_p90_kg_total: float
    h2_baseline_flat_kg_total: float
    pv_energy_mwh_total: float
    mean_v_cell_v: float
    mean_eta_faraday_pct: float
    hourly_series: List[HourlyForecastPoint]


class CustomForecastRequest(BaseModel):
    """Request payload for forecasting at any clicked coordinate on the India map."""
    latitude: float = Field(default=17.3850, ge=-90.0, le=90.0, description="Latitude in decimal degrees")
    longitude: float = Field(default=78.4867, ge=-180.0, le=180.0, description="Longitude in decimal degrees")
    location_label: Optional[str] = Field(default="Hyderabad Custom Site", max_length=120)
    model_tier: ModelTierType = Field(default="quantile", description="Forecasting tier to execute")
    horizon_hours: int = Field(default=24, ge=24, le=168, description="Forecast window in hours (24, 48, or 168)")
    pv_capacity_mw: float = Field(default=10.0, ge=0.5, le=500.0, description="Solar PV & PEM plant capacity (MW)")
    target_date: Optional[str] = Field(default="2023-10-26", description="Reference calendar date (YYYY-MM-DD)")

    @field_validator("horizon_hours")
    @classmethod
    def validate_horizon_multiple(cls, v: int) -> int:
        """Enforces standard day-ahead / multi-day dispatch horizons."""
        if v not in (24, 48, 72, 168):
            raise ValueError("horizon_hours must be one of 24, 48, 72, or 168 hours.")
        return v


class TechnoEconomicRequest(BaseModel):
    """Interactive financial simulation sliders for Monte Carlo LCOH analysis."""
    hub_id: str = Field(default="bhadla", description="Anchor hub ID for tariff/climate defaults")
    run_id: Optional[int] = Field(default=None, description="Optional forecast run_id to link in SQLite")
    pv_capacity_mw: float = Field(default=10.0, ge=0.5, le=500.0)
    electrolyzer_capacity_mw: float = Field(default=10.0, ge=0.5, le=500.0)
    electrolyzer_capex_usd_kw: float = Field(default=700.0, ge=250.0, le=2000.0)
    pv_capex_inr_kw: float = Field(default=42000.0, ge=20000.0, le=80000.0)
    grid_tariff_inr_kwh: float = Field(default=3.80, ge=1.0, le=12.0)
    water_cost_inr_liter: float = Field(default=0.12, ge=0.01, le=1.0)
    discount_rate_pct: float = Field(default=8.5, ge=3.0, le=20.0)
    target_utilization_cf: float = Field(default=0.55, ge=0.0, le=0.90)
    uncertainty_spread_pct: float = Field(default=15.0, ge=0.0, le=35.0)
    n_iterations: int = Field(default=1500, ge=200, le=5000)
    h2_annual_p50_tonnes: Optional[float] = Field(default=None, gt=0.0)


class TechnoEconomicResponse(BaseModel):
    """Monte Carlo LCOH risk distribution, sensitivity drivers, and NGHM benchmark output."""
    lcoh_run_id: Optional[int] = None
    hub_id: str
    state_name: str
    discom_region: str
    operation_mode: str
    n_iterations: int
    target_utilization_cf: float
    h2_p50_tonnes_yr: float
    solar_share_pct: float
    lcoh_p10_inr_kg: float
    lcoh_p50_inr_kg: float
    lcoh_p90_inr_kg: float
    lcoh_mean_inr_kg: float
    lcoh_std_inr_kg: float
    lcoh_p50_usd_kg: float
    prob_beat_current_bid_pct: float
    prob_reach_orf_2030_pct: float
    co2_avoided_p50_tonnes_yr: float
    cost_breakdown_p50_inr_kg: Dict[str, float]
    sensitivity_drivers: List[Dict]
    histogram_bins: List[float]
    histogram_counts: List[int]
    nghm_benchmarks: Dict[str, object]


class ForecastRunSummary(BaseModel):
    """Lightweight representation of a saved ForecastRun record."""
    run_id: int
    hub_id: Optional[str]
    location_label: Optional[str]
    latitude: float
    longitude: float
    model_tier: str
    horizon_hours: int
    h2_yield_kg_day: float
    pv_energy_mwh_day: float
    cache_hit: bool
    created_at: str


class LcohRunSummary(BaseModel):
    """Lightweight representation of a saved LcohRun record."""
    lcoh_run_id: int
    run_id: Optional[int]
    hub_id: Optional[str]
    operation_mode: str
    discount_rate: float
    grid_tariff_inr_kwh: float
    mc_iterations: int
    lcoh_p10_inr_kg: float
    lcoh_p50_inr_kg: float
    lcoh_p90_inr_kg: float
    co2_avoided_tonnes_yr: float
    created_at: str


class RunHistoryResponse(BaseModel):
    """Historical forecast and LCOH simulation runs persisted in SQLite."""
    forecast_runs: List[ForecastRunSummary]
    lcoh_runs: List[LcohRunSummary]
