# H2-Grid India: Subphase 4.5 — Hourly Green Hydrogen Yield Conversion & Validation
# Couples P10/P50/P90 solar forecasts with PV thermal derating and PEM electrolyzer physics.
# Computes annual green hydrogen production (tonnes/yr) across all 4 Indian benchmark hubs.
# Benchmarks realistic digital-twin yields against the baseline flat-efficiency formula.

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.models.cross_val import HUBS
from src.physics.pem_electrolyzer import (
    ElectrolyzerConfig,
    simulate_electrolyzer_hourly,
)
from src.physics.pv_model import (
    PVArrayConfig,
    simulate_pv_power_kw,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


@dataclass
class HubPhysicsSummary:
    """Annual 2023 electrochemical and photovoltaic digital-twin performance summary."""
    hub_id: str
    plant_capacity_mw: float
    total_hours: int
    active_operating_hours: int
    capacity_factor_pct: float
    cold_start_events: int
    mean_daytime_t_cell_c: float
    pv_thermal_loss_pct: float
    mean_v_cell_v: float
    mean_eta_faraday_pct: float
    mean_sec_kwh_per_kg: float
    h2_p10_tonnes_yr: float
    h2_p50_tonnes_yr: float
    h2_p90_tonnes_yr: float
    h2_actual_ground_truth_tonnes_yr: float
    h2_baseline_flat_tonnes_yr: float
    flat_formula_overestimation_pct: float


def simulate_site_hydrogen(
    ghi_wm2: np.ndarray,
    temp_amb_c: np.ndarray,
    wind_speed_ms: np.ndarray,
    pv_config: PVArrayConfig = PVArrayConfig(capacity_mw=10.0),
    elec_config: ElectrolyzerConfig = ElectrolyzerConfig(rated_capacity_mw=10.0),
) -> Dict[str, np.ndarray]:
    """
    End-to-end deterministic conversion from hourly solar irradiance & weather
    into PV power and PEM green hydrogen production.
    """
    pv_out = simulate_pv_power_kw(
        ghi_wm2=ghi_wm2,
        temp_amb_c=temp_amb_c,
        wind_speed_ms=wind_speed_ms,
        config=pv_config,
        apply_wind_cooling=True,
    )
    elec_out = simulate_electrolyzer_hourly(
        p_pv_kw=pv_out["p_pv_kw"],
        config=elec_config,
    )

    return {
        **pv_out,
        **elec_out,
    }


def run_hub_physics_2023(
    hub_id: str,
    plant_mw: float = 10.0,
    save_results: bool = True,
) -> HubPhysicsSummary:
    """
    Executes the full Phase 4 Digital Twin on a hub's 2023 P10/P50/P90 forecasts
    plus ground-truth weather, comparing against the flat-efficiency baseline.
    """
    hub_id = hub_id.lower().strip()
    preds_path = PROCESSED_DIR / f"{hub_id}_quantile_preds.parquet"
    feat_path = PROCESSED_DIR / f"{hub_id}_features_unscaled.parquet"

    if not preds_path.exists() or not feat_path.exists():
        raise FileNotFoundError(
            f"Required Phase 2/3 files missing for {hub_id}. Ensure {preds_path} and {feat_path} exist."
        )

    preds_df = pd.read_parquet(preds_path)
    feat_df = pd.read_parquet(feat_path).loc[preds_df.index]

    temp_c = feat_df["temperature"].to_numpy()
    wind_ms = feat_df["wind_speed"].to_numpy()

    pv_cfg = PVArrayConfig(capacity_mw=plant_mw)
    elec_cfg = ElectrolyzerConfig(rated_capacity_mw=plant_mw)

    # Run Digital Twin across P10, P50, P90, and Ground Truth GHI
    sim_p10 = simulate_site_hydrogen(preds_df["p10"].to_numpy(), temp_c, wind_ms, pv_cfg, elec_cfg)
    sim_p50 = simulate_site_hydrogen(preds_df["p50"].to_numpy(), temp_c, wind_ms, pv_cfg, elec_cfg)
    sim_p90 = simulate_site_hydrogen(preds_df["p90"].to_numpy(), temp_c, wind_ms, pv_cfg, elec_cfg)
    sim_true = simulate_site_hydrogen(preds_df["y_true"].to_numpy(), temp_c, wind_ms, pv_cfg, elec_cfg)

    # Aggregate annual statistics on P50 median digital twin
    active_mask = sim_p50["is_active"]
    day_mask = preds_df["p50"].to_numpy() > 5.0

    pv_actual_mwh = float(np.sum(sim_p50["p_pv_kw"]) / 1000.0)
    pv_ideal_mwh = float(np.sum(sim_p50["p_pv_ideal_kw"]) / 1000.0)
    thermal_loss_pct = ((pv_ideal_mwh - pv_actual_mwh) / pv_ideal_mwh * 100.0) if pv_ideal_mwh > 0 else 0.0

    # Annual Hydrogen yield in metric tonnes (1 tonne = 1,000 kg)
    h2_p10_t = float(np.sum(sim_p10["h2_kg_hr"]) / 1000.0)
    h2_p50_t = float(np.sum(sim_p50["h2_kg_hr"]) / 1000.0)
    h2_p90_t = float(np.sum(sim_p90["h2_kg_hr"]) / 1000.0)
    h2_true_t = float(np.sum(sim_true["h2_kg_hr"]) / 1000.0)
    h2_flat_t = float(np.sum(sim_p50["h2_baseline_flat_kg_hr"]) / 1000.0)

    overest_pct = ((h2_flat_t - h2_p50_t) / h2_p50_t * 100.0) if h2_p50_t > 0 else 0.0
    capacity_factor = (float(np.sum(sim_p50["p_pv_kw"])) / (len(preds_df) * plant_mw * 1000.0)) * 100.0

    summary = HubPhysicsSummary(
        hub_id=hub_id,
        plant_capacity_mw=plant_mw,
        total_hours=int(len(preds_df)),
        active_operating_hours=int(np.sum(active_mask)),
        capacity_factor_pct=round(capacity_factor, 2),
        cold_start_events=int(np.sum(sim_p50["is_cold_start"])),
        mean_daytime_t_cell_c=round(float(np.mean(sim_p50["t_cell_c"][day_mask])), 2),
        pv_thermal_loss_pct=round(thermal_loss_pct, 2),
        mean_v_cell_v=round(float(np.mean(sim_p50["v_cell_v"][active_mask])), 3),
        mean_eta_faraday_pct=round(float(np.mean(sim_p50["eta_faraday"][active_mask]) * 100.0), 2),
        mean_sec_kwh_per_kg=round(float(np.mean(sim_p50["sec_kwh_kg"][active_mask])), 2),
        h2_p10_tonnes_yr=round(h2_p10_t, 2),
        h2_p50_tonnes_yr=round(h2_p50_t, 2),
        h2_p90_tonnes_yr=round(h2_p90_t, 2),
        h2_actual_ground_truth_tonnes_yr=round(h2_true_t, 2),
        h2_baseline_flat_tonnes_yr=round(h2_flat_t, 2),
        flat_formula_overestimation_pct=round(overest_pct, 2),
    )

    if save_results:
        out_df = pd.DataFrame(
            {
                "ghi_p10": preds_df["p10"],
                "ghi_p50": preds_df["p50"],
                "ghi_p90": preds_df["p90"],
                "temp_amb_c": temp_c,
                "wind_speed_ms": wind_ms,
                "t_cell_p50_c": sim_p50["t_cell_c"],
                "p_pv_p50_kw": sim_p50["p_pv_kw"],
                "v_cell_p50_v": sim_p50["v_cell_v"],
                "eta_faraday_p50": sim_p50["eta_faraday"],
                "h2_p10_kg_hr": sim_p10["h2_kg_hr"],
                "h2_p50_kg_hr": sim_p50["h2_kg_hr"],
                "h2_p90_kg_hr": sim_p90["h2_kg_hr"],
                "h2_true_kg_hr": sim_true["h2_kg_hr"],
                "h2_baseline_flat_kg_hr": sim_p50["h2_baseline_flat_kg_hr"],
            },
            index=preds_df.index,
        )
        out_df.to_parquet(PROCESSED_DIR / f"{hub_id}_h2_yield_2023.parquet")

    return summary


def run_phase4_all_hubs(plant_mw: float = 10.0) -> Dict[str, Dict]:
    """Runs the complete Phase 4 Electrochemical Digital Twin across all 4 hubs."""
    print("=" * 96)
    print(f"H2-Grid India: Phase 4 Electrochemical Digital Twin ({plant_mw:.0f} MW Solar-PEM Plant, Year 2023)")
    print("=" * 96)

    all_summaries = {}
    for hub in HUBS:
        s = run_hub_physics_2023(hub, plant_mw=plant_mw, save_results=True)
        all_summaries[hub] = asdict(s)
        print(f"\n>>> Hub: {hub.upper()} (Capacity Factor: {s.capacity_factor_pct}% | Active Hrs: {s.active_operating_hours:,}/8,760)")
        print(f"    PV Thermal Profile : Mean Cell Temp = {s.mean_daytime_t_cell_c}°C | Heat Derating Loss = -{s.pv_thermal_loss_pct}%")
        print(f"    PEM Stack Physics  : Avg V_cell = {s.mean_v_cell_v}V | Faraday Eff = {s.mean_eta_faraday_pct}% | SEC = {s.mean_sec_kwh_per_kg} kWh/kg")
        print(f"    2023 H2 Production : P10={s.h2_p10_tonnes_yr} t | P50={s.h2_p50_tonnes_yr} t | P90={s.h2_p90_tonnes_yr} t (Actual: {s.h2_actual_ground_truth_tonnes_yr} t)")
        print(f"    Baseline Flat-75%  : {s.h2_baseline_flat_tonnes_yr} t/yr -> Flat formula overestimates real output by +{s.flat_formula_overestimation_pct}%!")

    summary_path = PROCESSED_DIR / "phase4_physics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)

    print("\n" + "=" * 96)
    print(f"{'Hub':<15} | {'PV Loss':<8} | {'V_cell':<7} | {'SEC (kWh/kg)':<12} | {'P10/P50/P90 H2 (t/yr)':<24} | {'Flat Bias':<10}")
    print("-" * 96)
    for hub, s in all_summaries.items():
        bands = f"{s['h2_p10_tonnes_yr']:.0f} / {s['h2_p50_tonnes_yr']:.0f} / {s['h2_p90_tonnes_yr']:.0f}"
        print(
            f"{hub.capitalize():<15} | -{s['pv_thermal_loss_pct']:<6.1f}% | {s['mean_v_cell_v']:<6.3f}V | "
            f"{s['mean_sec_kwh_per_kg']:<12.2f} | {bands:<24} | +{s['flat_formula_overestimation_pct']:<7.1f}%"
        )
    print("=" * 96)
    print(f"[SUCCESS] Saved Phase 4 Physics Summary -> {summary_path}")
    return all_summaries


if __name__ == "__main__":
    run_phase4_all_hubs(plant_mw=10.0)
