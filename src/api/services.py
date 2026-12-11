# H2-Grid India: Subphase 6.4 — Core Inference & Simulation Orchestration Services
# Bridges trained AI models, NASA POWER live telemetry, Phase 4 PEM Twin, and Phase 5 LCOH.
# Integrates deterministic 24h TTL caching and SQLite run logging for instant API delivery.
# Implements Haversine climate-anchor matching and local pvlib geometry for custom map clicks.

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from database.db import (
    get_hub,
    list_forecast_runs,
    list_hubs,
    list_lcoh_runs,
    save_forecast_run,
    save_lcoh_run,
)
from src.api.cache import api_cache, build_cache_key
from src.api.schemas import (
    CustomForecastRequest,
    ForecastResponse,
    ForecastRunSummary,
    HourlyForecastPoint,
    HubListResponse,
    HubSummaryItem,
    LcohRunSummary,
    RunHistoryResponse,
    TechnoEconomicRequest,
    TechnoEconomicResponse,
)
from src.data.download_hubs import BENCHMARK_HUBS
from src.data.nasa_client import NASAClient
from src.economics.india_tariffs import (
    NGHM_BENCHMARKS,
    EconomicRangeConfig,
    get_hub_tariffs,
)
from src.economics.monte_carlo import run_monte_carlo_lcoh
from src.features.astronomy import compute_solar_geometry
from src.features.lags import compute_autoregressive_lags
from src.features.monsoon import compute_monsoon_seasonal_flags
from src.features.temporal import compute_cyclical_temporal_features
from src.physics.hydrogen_yield import simulate_site_hydrogen
from src.physics.pem_electrolyzer import ElectrolyzerConfig
from src.physics.pv_model import PVArrayConfig

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def _load_json_safe(filename: str) -> Dict:
    """Loads precomputed benchmark summary JSON files from data/processed/."""
    path = PROCESSED_DIR / filename
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in kilometers between two GPS coordinates."""
    r_earth = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    return 2.0 * r_earth * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def find_nearest_anchor_hub(latitude: float, longitude: float) -> Tuple[str, float]:
    """
    Maps arbitrary Indian coordinates to the most representative climate-zone anchor hub
    and computes exact great-circle distance in km.
    """
    inside_india = (6.0 <= latitude <= 38.0) and (68.0 <= longitude <= 98.0)
    if inside_india:
        # North-East India & Kerala/Western Ghats -> Wet Tropical / Monsoon anchor (Palakkad)
        if (latitude >= 21.5 and longitude >= 88.0) or (latitude <= 16.0 and longitude <= 76.8):
            anchor = "palakkad"
        # East & Peninsular Coastal Corridor -> Tropical Coastal anchor (Ramanathapuram)
        elif latitude <= 21.5 and longitude >= 78.2:
            anchor = "ramanathapuram"
        # North & North-West Arid/Composite Belt -> Hot Arid Desert anchor (Bhadla)
        elif latitude >= 22.0 and longitude < 78.0:
            anchor = "bhadla"
        # Central & Deccan Plateau -> Semi-Arid Deccan anchor (Pavagada)
        else:
            anchor = "pavagada"
        dist = _haversine_km(
            latitude, longitude, BENCHMARK_HUBS[anchor]["latitude"], BENCHMARK_HUBS[anchor]["longitude"]
        )
        return anchor, round(dist, 1)

    best_hub = "bhadla"
    best_dist = float("inf")
    for hub_id, meta in BENCHMARK_HUBS.items():
        dist = _haversine_km(latitude, longitude, meta["latitude"], meta["longitude"])
        if dist < best_dist:
            best_dist = dist
            best_hub = hub_id
    return best_hub, round(best_dist, 1)


def _assemble_hourly_response_points(
    timestamps: pd.DatetimeIndex,
    ghi_p10: np.ndarray,
    ghi_p50: np.ndarray,
    ghi_p90: np.ndarray,
    temp_c: np.ndarray,
    wind_ms: np.ndarray,
    pv_capacity_mw: float,
) -> Tuple[List[HourlyForecastPoint], Dict[str, float]]:
    """
    Runs Phase 4 PV + PEM Digital Twin on hourly GHI arrays and packs API response points.
    """
    pv_cfg = PVArrayConfig(capacity_mw=pv_capacity_mw)
    elec_cfg = ElectrolyzerConfig(rated_capacity_mw=pv_capacity_mw)

    sim_p10 = simulate_site_hydrogen(ghi_p10, temp_c, wind_ms, pv_cfg, elec_cfg)
    sim_p50 = simulate_site_hydrogen(ghi_p50, temp_c, wind_ms, pv_cfg, elec_cfg)
    sim_p90 = simulate_site_hydrogen(ghi_p90, temp_c, wind_ms, pv_cfg, elec_cfg)

    points: List[HourlyForecastPoint] = []
    for idx, ts in enumerate(timestamps):
        points.append(
            HourlyForecastPoint(
                timestamp=ts.strftime("%Y-%m-%d %H:%M"),
                ghi_p10_wm2=round(float(ghi_p10[idx]), 2),
                ghi_p50_wm2=round(float(ghi_p50[idx]), 2),
                ghi_p90_wm2=round(float(ghi_p90[idx]), 2),
                temp_amb_c=round(float(temp_c[idx]), 2),
                wind_speed_ms=round(float(wind_ms[idx]), 2),
                pv_power_kw=round(float(sim_p50["p_pv_kw"][idx]), 2),
                electrolyzer_current_a=round(float(sim_p50["current_a"][idx]), 1),
                h2_p10_kg_hr=round(float(sim_p10["h2_kg_hr"][idx]), 2),
                h2_p50_kg_hr=round(float(sim_p50["h2_kg_hr"][idx]), 2),
                h2_p90_kg_hr=round(float(sim_p90["h2_kg_hr"][idx]), 2),
                h2_baseline_flat_kg_hr=round(float(sim_p50["h2_baseline_flat_kg_hr"][idx]), 2),
            )
        )

    active = sim_p50["is_active"]
    mean_v = float(np.mean(sim_p50["v_cell_v"][active])) if active.any() else 0.0
    mean_eta = float(np.mean(sim_p50["eta_faraday"][active]) * 100.0) if active.any() else 0.0

    totals = {
        "h2_p10_kg_total": round(float(np.sum(sim_p10["h2_kg_hr"])), 2),
        "h2_p50_kg_total": round(float(np.sum(sim_p50["h2_kg_hr"])), 2),
        "h2_p90_kg_total": round(float(np.sum(sim_p90["h2_kg_hr"])), 2),
        "h2_baseline_flat_kg_total": round(float(np.sum(sim_p50["h2_baseline_flat_kg_hr"])), 2),
        "pv_energy_mwh_total": round(float(np.sum(sim_p50["p_pv_kw"]) / 1000.0), 3),
        "mean_v_cell_v": round(mean_v, 3),
        "mean_eta_faraday_pct": round(mean_eta, 2),
    }
    return points, totals


def list_hubs_service(db: Session) -> HubListResponse:
    """Combines SQLite hub registry with precomputed AI, Physics, and LCOH benchmarks."""
    hubs = list_hubs(db)
    p3 = _load_json_safe("master_benchmark_report.json").get("champions_by_hub", {})
    p4 = _load_json_safe("phase4_physics_summary.json")
    p5 = _load_json_safe("phase5_economics_summary.json").get("hybrid_open_access_55pct_cf", {})

    items: List[HubSummaryItem] = []
    for h in hubs:
        c = p3.get(h.hub_id, {})
        phys = p4.get(h.hub_id, {})
        econ = p5.get(h.hub_id, {})
        items.append(
            HubSummaryItem(
                hub_id=h.hub_id,
                name=h.name,
                latitude=h.latitude,
                longitude=h.longitude,
                climate_zone=h.climate_zone,
                description=h.description,
                pv_capacity_mw=h.pv_capacity_mw,
                champion_model=c.get("champion_model", "Quantile P50"),
                daytime_r2=c.get("r2_daytime", 0.98),
                daytime_rmse_wm2=c.get("rmse_daytime", 40.0),
                h2_p50_tonnes_yr=phys.get("h2_p50_tonnes_yr", 198.0),
                lcoh_p50_inr_kg=econ.get("lcoh_p50_inr_kg", 350.0),
                prob_beat_current_bid_pct=econ.get("prob_beat_current_bid_pct", 99.0),
            )
        )
    return HubListResponse(total_hubs=len(items), hubs=items)


def _slice_horizon_window(df: pd.DataFrame, target_date: str, horizon_hours: int) -> pd.DataFrame:
    """Slices a contiguous horizon window from 2023 test predictions safely."""
    try:
        start_ts = pd.Timestamp(f"{target_date} 00:00:00")
        # Map any non-2023 query date onto the equivalent month/day in our 2023 test baseline
        start_ts = start_ts.replace(year=2023)
    except Exception:
        start_ts = pd.Timestamp("2023-10-26 00:00:00")

    pos = df.index.searchsorted(start_ts)
    if pos + horizon_hours > len(df):
        pos = max(0, len(df) - horizon_hours)
    return df.iloc[pos : pos + horizon_hours]


def get_hub_forecast_service(
    db: Session,
    hub_id: str,
    horizon_hours: int = 24,
    model_tier: str = "quantile",
    pv_capacity_mw: float = 10.0,
    target_date: str = "2023-10-26",
) -> ForecastResponse:
    """
    Returns hourly solar and green hydrogen forecast for a designated Indian hub.
    Serves sub-5ms cached responses on repeat queries and logs runs to SQLite.
    """
    t0 = time.perf_counter()
    hub_id = hub_id.lower().strip()
    hub_row = get_hub(db, hub_id)
    if hub_row is None:
        raise ValueError(f"Unknown benchmark hub '{hub_id}'.")

    cache_key = build_cache_key(
        "hub_forecast",
        hub_id=hub_id,
        horizon=horizon_hours,
        model=model_tier,
        pv_mw=pv_capacity_mw,
        date=target_date,
    )
    cached = api_cache.get(cache_key)
    if cached is not None:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cached_copy = dict(cached)
        cached_copy["cache_hit"] = True
        cached_copy["latency_ms"] = latency_ms
        return ForecastResponse(**cached_copy)

    # Load model predictions + unscaled weather features
    q_preds = pd.read_parquet(PROCESSED_DIR / f"{hub_id}_quantile_preds.parquet")
    feat_df = pd.read_parquet(PROCESSED_DIR / f"{hub_id}_features_unscaled.parquet")

    if model_tier == "quantile":
        merged = q_preds.join(feat_df[["temperature", "wind_speed"]], how="inner")
        win = _slice_horizon_window(merged, target_date, horizon_hours)
        ghi_p10 = win["p10"].to_numpy()
        ghi_p50 = win["p50"].to_numpy()
        ghi_p90 = win["p90"].to_numpy()
    else:
        tier_col_map = {
            "lightgbm": "y_pred_lightgbm",
            "bilstm": "y_pred_bilstm",
            "sarima": "y_pred_sarima",
        }
        tier_df = pd.read_parquet(PROCESSED_DIR / f"{hub_id}_{model_tier}_preds.parquet")
        pred_col = tier_col_map[model_tier]
        merged = tier_df[[pred_col]].join(feat_df[["temperature", "wind_speed"]], how="inner")
        win = _slice_horizon_window(merged, target_date, horizon_hours)
        p_val = win[pred_col].to_numpy()
        ghi_p10, ghi_p50, ghi_p90 = p_val, p_val, p_val

    points, totals = _assemble_hourly_response_points(
        timestamps=win.index,
        ghi_p10=ghi_p10,
        ghi_p50=ghi_p50,
        ghi_p90=ghi_p90,
        temp_c=win["temperature"].to_numpy(),
        wind_ms=win["wind_speed"].to_numpy(),
        pv_capacity_mw=pv_capacity_mw,
    )

    h2_day_avg = totals["h2_p50_kg_total"] / max(horizon_hours / 24.0, 1.0)
    run = save_forecast_run(
        db=db,
        hub_id=hub_id,
        latitude=hub_row.latitude,
        longitude=hub_row.longitude,
        location_label=hub_row.name,
        model_tier=model_tier,
        horizon_hours=horizon_hours,
        p10_series=[pt.ghi_p10_wm2 for pt in points],
        p50_series=[pt.ghi_p50_wm2 for pt in points],
        p90_series=[pt.ghi_p90_wm2 for pt in points],
        h2_yield_kg_day=round(h2_day_avg, 2),
        pv_energy_mwh_day=round(totals["pv_energy_mwh_total"] / max(horizon_hours / 24.0, 1.0), 3),
        cache_hit=False,
    )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = ForecastResponse(
        run_id=run.run_id,
        hub_id=hub_id,
        location_label=hub_row.name,
        latitude=hub_row.latitude,
        longitude=hub_row.longitude,
        climate_zone=hub_row.climate_zone,
        nearest_anchor_hub=hub_id,
        weather_source="Pre-Processed NASA POWER 2023 Holdout + Trained Models",
        spatial_caveat=None,
        model_tier=model_tier,
        horizon_hours=horizon_hours,
        pv_capacity_mw=pv_capacity_mw,
        cache_hit=False,
        latency_ms=latency_ms,
        hourly_series=points,
        **totals,
    )
    api_cache.set(cache_key, payload.model_dump())
    return payload


def run_custom_coordinate_forecast_service(
    db: Session,
    req: CustomForecastRequest,
) -> ForecastResponse:
    """
    Executes Pan-India custom coordinate forecasting via:
      1. Nearest climatic anchor matching + India envelope check.
      2. Deterministic pvlib astronomical geometry at exact clicked coordinates.
      3. Live NASA POWER telemetry pull (cached) with fast anchor-climate fallback if offline.
      4. Phase 4 PEM Digital Twin conversion & SQLite persistence.
    """
    t0 = time.perf_counter()
    anchor_id, dist_km = find_nearest_anchor_hub(req.latitude, req.longitude)
    anchor_meta = BENCHMARK_HUBS[anchor_id]
    target_date_str = req.target_date or "2023-10-26"

    cache_key = build_cache_key(
        "custom_forecast",
        lat=req.latitude,
        lon=req.longitude,
        model=req.model_tier,
        horizon=req.horizon_hours,
        pv_mw=req.pv_capacity_mw,
        date=target_date_str,
    )
    cached = api_cache.get(cache_key)
    if cached is not None:
        cached_copy = dict(cached)
        cached_copy["cache_hit"] = True
        cached_copy["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return ForecastResponse(**cached_copy)

    # Check whether coordinate lies inside Indian geographic envelope
    inside_india = (6.0 <= req.latitude <= 38.0) and (68.0 <= req.longitude <= 98.0)
    caveat_parts = [
        f"Spatial transfer matched to nearest climate anchor '{anchor_meta['name']}' ({dist_km:.0f} km away)."
    ]
    if not inside_india:
        caveat_parts.append("Coordinates fall outside India's calibrated geographic envelope; treat cloud attenuation as exploratory.")

    # Attempt fast live NASA POWER fetch (10-day context window) or hit NASA cache
    weather_source = f"Regional Anchor Profile ({anchor_id.capitalize()}) + Local pvlib Geometry"
    live_df: Optional[pd.DataFrame] = None
    try:
        parsed_target = datetime.strptime(target_date_str, "%Y-%m-%d").date()
    except Exception:
        parsed_target = datetime(2024, 10, 26).date()

    # NASA POWER CERES radiation archives lag by ~1-2 weeks; map future/recent dates to latest complete year (2024)
    latest_complete_cutoff = (datetime.now(timezone.utc).date() - timedelta(days=20))
    if parsed_target > latest_complete_cutoff:
        nasa_end_dt = parsed_target.replace(year=2024)
    else:
        nasa_end_dt = parsed_target
    nasa_start_dt = nasa_end_dt - timedelta(days=10)

    nasa_cache_key = build_cache_key(
        "nasa_recent", lat=req.latitude, lon=req.longitude, end=nasa_end_dt.strftime("%Y%m%d")
    )
    cached_nasa = api_cache.get(nasa_cache_key)

    if cached_nasa is not None:
        live_df = pd.DataFrame(cached_nasa)
        live_df.index = pd.to_datetime(live_df.index)
        weather_source = "NASA POWER Live Telemetry (Cached) + Local pvlib Geometry"
    else:
        try:
            client = NASAClient(max_retries=1, backoff_factor=0.5, timeout=6)
            fetched = client.fetch_hourly_data(
                latitude=req.latitude,
                longitude=req.longitude,
                start_date=nasa_start_dt.strftime("%Y%m%d"),
                end_date=nasa_end_dt.strftime("%Y%m%d"),
            )
            if len(fetched) >= 192 and int(fetched["ghi"].notna().sum()) >= 192:
                live_df = fetched.interpolate(method="time").bfill().ffill()
                live_df["ghi"] = live_df["ghi"].clip(lower=0.0)
                serializable = live_df.copy()
                serializable.index = serializable.index.astype(str)
                api_cache.set(nasa_cache_key, serializable.to_dict())
                weather_source = "NASA POWER Live Telemetry + Local pvlib Geometry"
        except Exception:
            live_df = None

    # Build feature window & predict using anchor hub's trained Quantile / LightGBM model
    anchor_feats = pd.read_parquet(PROCESSED_DIR / f"{anchor_id}_features_unscaled.parquet")
    win_anchor = _slice_horizon_window(anchor_feats, target_date_str, req.horizon_hours)
    target_timestamps = win_anchor.index

    if live_df is not None:
        # Enrich live NASA telemetry with local pvlib physics & feature engineering
        enriched = compute_solar_geometry(live_df, req.latitude, req.longitude)
        enriched = compute_cyclical_temporal_features(enriched)
        enriched = compute_autoregressive_lags(enriched)
        enriched = compute_monsoon_seasonal_flags(enriched)
        recent_slice = enriched.iloc[-req.horizon_hours :]
        feature_cols = [c for c in anchor_feats.columns if c not in ("ghi", "dni")]
        X_custom = recent_slice[feature_cols]
        temp_arr = recent_slice["temperature"].to_numpy()
        wind_arr = recent_slice["wind_speed"].to_numpy()
        local_elev = recent_slice["solar_elevation"].to_numpy()
        target_timestamps = recent_slice.index
    else:
        # Local pvlib solar geometry at exact clicked coordinates combined with anchor meteorology
        base_weather = win_anchor[["ghi", "dni", "temperature", "humidity", "wind_speed", "pressure"]].copy()
        local_geom = compute_solar_geometry(base_weather, req.latitude, req.longitude)
        # Adjust anchor GHI softly by local vs anchor cos(zenith) ratio during daytime
        anchor_cos = np.maximum(win_anchor["cos_zenith"].to_numpy(), 0.05)
        local_cos = np.maximum(local_geom["cos_zenith"].to_numpy(), 0.0)
        cos_ratio = np.where(local_geom["solar_elevation"].to_numpy() > 0.0, np.clip(local_cos / anchor_cos, 0.5, 1.35), 0.0)

        adjusted_df = win_anchor.copy()
        for col in ["solar_zenith", "solar_elevation", "solar_azimuth", "solar_declination", "hour_angle", "cos_zenith"]:
            adjusted_df[col] = local_geom[col].values
        for lag_col in ["ghi_lag_1", "ghi_lag_2", "ghi_lag_24", "ghi_lag_168", "ghi_rolling_mean_6h"]:
            adjusted_df[lag_col] = adjusted_df[lag_col].to_numpy() * np.where(local_geom["solar_elevation"].to_numpy() > 0.0, cos_ratio, 0.0)

        feature_cols = [c for c in anchor_feats.columns if c not in ("ghi", "dni")]
        X_custom = adjusted_df[feature_cols]
        temp_arr = adjusted_df["temperature"].to_numpy()
        wind_arr = adjusted_df["wind_speed"].to_numpy()
        local_elev = adjusted_df["solar_elevation"].to_numpy()

    # Run trained quantile or LightGBM model from nearest anchor hub
    if req.model_tier == "lightgbm":
        lgb_model = joblib.load(PROCESSED_DIR / f"{anchor_id}_lightgbm.joblib")
        pred = np.clip(lgb_model.predict(X_custom), 0.0, None)
        pred[local_elev <= 0.0] = 0.0
        ghi_p10, ghi_p50, ghi_p90 = pred, pred, pred
    else:
        q_models = joblib.load(PROCESSED_DIR / f"{anchor_id}_quantile_models.joblib")
        raw_q = []
        for label in ("p10", "p50", "p90"):
            p = np.clip(q_models[label].predict(X_custom), 0.0, None)
            p[local_elev <= 0.0] = 0.0
            raw_q.append(p)
        stacked = np.vstack(raw_q)
        stacked.sort(axis=0)
        ghi_p10, ghi_p50, ghi_p90 = stacked[0], stacked[1], stacked[2]

    points, totals = _assemble_hourly_response_points(
        timestamps=target_timestamps,
        ghi_p10=ghi_p10,
        ghi_p50=ghi_p50,
        ghi_p90=ghi_p90,
        temp_c=temp_arr,
        wind_ms=wind_arr,
        pv_capacity_mw=req.pv_capacity_mw,
    )

    h2_day_avg = totals["h2_p50_kg_total"] / max(req.horizon_hours / 24.0, 1.0)
    run = save_forecast_run(
        db=db,
        hub_id=None,
        latitude=req.latitude,
        longitude=req.longitude,
        location_label=req.location_label or f"Custom ({req.latitude:.2f}, {req.longitude:.2f})",
        model_tier=req.model_tier,
        horizon_hours=req.horizon_hours,
        p10_series=[pt.ghi_p10_wm2 for pt in points],
        p50_series=[pt.ghi_p50_wm2 for pt in points],
        p90_series=[pt.ghi_p90_wm2 for pt in points],
        h2_yield_kg_day=round(h2_day_avg, 2),
        pv_energy_mwh_day=round(totals["pv_energy_mwh_total"] / max(req.horizon_hours / 24.0, 1.0), 3),
        cache_hit=False,
    )

    payload = ForecastResponse(
        run_id=run.run_id,
        hub_id=None,
        location_label=req.location_label or f"Custom ({req.latitude:.2f}N, {req.longitude:.2f}E)",
        latitude=req.latitude,
        longitude=req.longitude,
        climate_zone=f"Matched: {anchor_meta['climate_zone']}",
        nearest_anchor_hub=anchor_id,
        weather_source=weather_source,
        spatial_caveat=" ".join(caveat_parts),
        model_tier=req.model_tier,
        horizon_hours=req.horizon_hours,
        pv_capacity_mw=req.pv_capacity_mw,
        cache_hit=False,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        hourly_series=points,
        **totals,
    )
    api_cache.set(cache_key, payload.model_dump())
    return payload


def run_techno_economic_service(
    db: Session,
    req: TechnoEconomicRequest,
) -> TechnoEconomicResponse:
    """
    Executes interactive Monte Carlo LCOH simulation from UI slider inputs and persists to SQLite.
    """
    hub_key = req.hub_id.lower().strip()
    p4_summary = _load_json_safe("phase4_physics_summary.json")
    anchor_p4 = p4_summary.get(hub_key) or p4_summary.get("pavagada", {})

    # Scale annual baseline solar H2 proportionally to requested PV MW capacity
    if req.h2_annual_p50_tonnes is not None:
        h2_p50 = req.h2_annual_p50_tonnes
        h2_p10 = h2_p50 * 0.92
        h2_p90 = h2_p50 * 1.08
    else:
        scale = req.pv_capacity_mw / float(anchor_p4.get("plant_capacity_mw", 10.0))
        h2_p10 = float(anchor_p4.get("h2_p10_tonnes_yr", 185.0)) * scale
        h2_p50 = float(anchor_p4.get("h2_p50_tonnes_yr", 200.0)) * scale
        h2_p90 = float(anchor_p4.get("h2_p90_tonnes_yr", 215.0)) * scale

    spread = req.uncertainty_spread_pct / 100.0

    def _band(center: float) -> Tuple[float, float, float]:
        if spread <= 0.0:
            return (center, center, center)
        return (center * (1.0 - spread), center, center * (1.0 + spread))

    elec_range = _band(req.electrolyzer_capex_usd_kw)
    pv_range = _band(req.pv_capex_inr_kw)
    wacc_center = req.discount_rate_pct / 100.0
    wacc_range = (max(0.02, wacc_center * (1.0 - spread)), wacc_center, min(0.25, wacc_center * (1.0 + spread))) if spread > 0 else (wacc_center, wacc_center, wacc_center)

    econ_cfg = EconomicRangeConfig(
        electrolyzer_capex_usd_kw=elec_range,
        pv_capex_inr_kw=pv_range,
        discount_rate=wacc_range,
    )

    sim = run_monte_carlo_lcoh(
        hub_id=hub_key,
        h2_p10_tonnes_yr=h2_p10,
        h2_p50_tonnes_yr=h2_p50,
        h2_p90_tonnes_yr=h2_p90,
        pv_capacity_mw=req.pv_capacity_mw,
        elec_capacity_mw=req.electrolyzer_capacity_mw,
        n_iterations=req.n_iterations,
        target_utilization_cf=req.target_utilization_cf,
        econ_cfg=econ_cfg,
        custom_grid_tariff_range=_band(req.grid_tariff_inr_kwh),
        custom_water_cost_range=_band(req.water_cost_inr_liter),
    )

    saved = save_lcoh_run(
        db=db,
        run_id=req.run_id,
        hub_id=hub_key,
        operation_mode=sim.operation_mode,
        capex_assumptions={"elec_usd_kw": req.electrolyzer_capex_usd_kw, "pv_inr_kw": req.pv_capex_inr_kw},
        opex_assumptions={"spread_pct": req.uncertainty_spread_pct, "utilization_cf": req.target_utilization_cf},
        discount_rate=wacc_center,
        grid_tariff_inr_kwh=req.grid_tariff_inr_kwh,
        water_cost_inr_liter=req.water_cost_inr_liter,
        mc_iterations=req.n_iterations,
        lcoh_p10_inr_kg=sim.lcoh_p10_inr_kg,
        lcoh_p50_inr_kg=sim.lcoh_p50_inr_kg,
        lcoh_p90_inr_kg=sim.lcoh_p90_inr_kg,
        co2_avoided_tonnes_yr=sim.co2_avoided_p50_tonnes_yr,
    )

    return TechnoEconomicResponse(
        lcoh_run_id=saved.lcoh_run_id,
        hub_id=sim.hub_id,
        state_name=sim.state_name,
        discom_region=sim.discom_region,
        operation_mode=sim.operation_mode,
        n_iterations=sim.n_iterations,
        target_utilization_cf=sim.target_utilization_cf,
        h2_p50_tonnes_yr=sim.h2_p50_tonnes_yr,
        solar_share_pct=sim.solar_share_pct,
        lcoh_p10_inr_kg=sim.lcoh_p10_inr_kg,
        lcoh_p50_inr_kg=sim.lcoh_p50_inr_kg,
        lcoh_p90_inr_kg=sim.lcoh_p90_inr_kg,
        lcoh_mean_inr_kg=sim.lcoh_mean_inr_kg,
        lcoh_std_inr_kg=sim.lcoh_std_inr_kg,
        lcoh_p50_usd_kg=sim.lcoh_p50_usd_kg,
        prob_beat_current_bid_pct=sim.prob_beat_current_bid_pct,
        prob_reach_orf_2030_pct=sim.prob_reach_orf_2030_pct,
        co2_avoided_p50_tonnes_yr=sim.co2_avoided_p50_tonnes_yr,
        cost_breakdown_p50_inr_kg=sim.cost_breakdown_p50_inr_kg,
        sensitivity_drivers=sim.sensitivity_drivers,
        histogram_bins=sim.histogram_bins,
        histogram_counts=sim.histogram_counts,
        nghm_benchmarks=NGHM_BENCHMARKS,
    )


def get_benchmarks_service() -> Dict:
    """Returns compiled Phase 3, Phase 4, and Phase 5 scientific benchmark summaries."""
    return {
        "phase3_forecasting": _load_json_safe("master_benchmark_report.json"),
        "phase4_physics": _load_json_safe("phase4_physics_summary.json"),
        "phase5_economics": _load_json_safe("phase5_economics_summary.json"),
    }


def get_run_history_service(db: Session, limit: int = 25) -> RunHistoryResponse:
    """Fetches recent simulation runs persisted in SQLite."""
    f_runs = [
        ForecastRunSummary(
            run_id=r.run_id,
            hub_id=r.hub_id,
            location_label=r.location_label,
            latitude=r.latitude,
            longitude=r.longitude,
            model_tier=r.model_tier,
            horizon_hours=r.horizon_hours,
            h2_yield_kg_day=r.h2_yield_kg_day,
            pv_energy_mwh_day=r.pv_energy_mwh_day,
            cache_hit=r.cache_hit,
            created_at=r.created_at.isoformat(),
        )
        for r in list_forecast_runs(db, limit=limit)
    ]

    l_runs = [
        LcohRunSummary(
            lcoh_run_id=r.lcoh_run_id,
            run_id=r.run_id,
            hub_id=r.hub_id,
            operation_mode=r.operation_mode,
            discount_rate=r.discount_rate,
            grid_tariff_inr_kwh=r.grid_tariff_inr_kwh,
            mc_iterations=r.mc_iterations,
            lcoh_p10_inr_kg=r.lcoh_p10_inr_kg,
            lcoh_p50_inr_kg=r.lcoh_p50_inr_kg,
            lcoh_p90_inr_kg=r.lcoh_p90_inr_kg,
            co2_avoided_tonnes_yr=r.co2_avoided_tonnes_yr,
            created_at=r.created_at.isoformat(),
        )
        for r in list_lcoh_runs(db, limit=limit)
    ]
    return RunHistoryResponse(forecast_runs=f_runs, lcoh_runs=l_runs)
