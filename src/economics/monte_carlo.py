# H2-Grid India: Subphases 5.3, 5.4 & 5.5 — Monte Carlo Risk & Sensitivity Engine
# Executes 1,500 stochastic iterations across CAPEX, tariffs, discount rate, and P10-P90 H2 yields.
# Computes LCOH risk percentiles (P10/P50/P90), Spearman sensitivity drivers, and CO2 offsets.
# Benchmarks probabilistic costs against India's Rs 397/kg current bid and 2030 NGHM targets.

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr

from src.economics.india_tariffs import (
    NGHM_BENCHMARKS,
    USD_TO_INR,
    EconomicRangeConfig,
    get_hub_tariffs,
)
from src.economics.lcoh_model import compute_lcoh_inr_per_kg
from src.models.cross_val import HUBS

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


@dataclass
class SensitivityDriver:
    """Ranked financial sensitivity metric for Tornado chart visualization."""
    parameter: str
    spearman_rho: float
    variance_share_pct: float
    direction: str


@dataclass
class MonteCarloLCOHSummary:
    """Probabilistic LCOH and NGHM policy comparison summary for a renewable hub."""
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


def _sample_triangular_or_fixed(
    rng: np.random.Generator,
    low_mode_high: Tuple[float, float, float],
    size: int,
) -> np.ndarray:
    """Safely samples a triangular distribution even when low == mode == high (slider fixed)."""
    low, mode, high = low_mode_high
    if high <= low:
        return np.full(size, float(mode), dtype=np.float64)
    return rng.triangular(left=low, mode=min(max(mode, low), high), right=high, size=size)


def run_monte_carlo_lcoh(
    hub_id: str,
    h2_p10_tonnes_yr: float,
    h2_p50_tonnes_yr: float,
    h2_p90_tonnes_yr: float,
    pv_capacity_mw: float = 10.0,
    elec_capacity_mw: float = 10.0,
    n_iterations: int = 1500,
    target_utilization_cf: float = 0.55,
    econ_cfg: EconomicRangeConfig = EconomicRangeConfig(),
    custom_grid_tariff_range: Optional[Tuple[float, float, float]] = None,
    custom_water_cost_range: Optional[Tuple[float, float, float]] = None,
    random_seed: int = 42,
) -> MonteCarloLCOHSummary:
    """
    Runs vectorized Monte Carlo financial risk simulation for green hydrogen production.
    Samples weather-driven solar H2 yield alongside regional CAPEX, tariff, and WACC uncertainties.
    """
    rng = np.random.default_rng(random_seed)
    tariffs = get_hub_tariffs(hub_id)

    grid_range = custom_grid_tariff_range or tariffs.grid_tariff_inr_kwh
    water_range = custom_water_cost_range or tariffs.water_cost_inr_liter

    # 1. Sample uncertain financial & weather parameters across N iterations
    h2_solar_kg = _sample_triangular_or_fixed(
        rng, (h2_p10_tonnes_yr * 1000.0, h2_p50_tonnes_yr * 1000.0, h2_p90_tonnes_yr * 1000.0), n_iterations
    )
    elec_capex_usd = _sample_triangular_or_fixed(rng, econ_cfg.electrolyzer_capex_usd_kw, n_iterations)
    pv_capex_inr = _sample_triangular_or_fixed(rng, econ_cfg.pv_capex_inr_kw, n_iterations)
    discount_rate = _sample_triangular_or_fixed(rng, econ_cfg.discount_rate, n_iterations)
    elec_om = _sample_triangular_or_fixed(rng, econ_cfg.elec_om_fraction, n_iterations)
    pv_om = _sample_triangular_or_fixed(rng, econ_cfg.pv_om_fraction, n_iterations)
    grid_tariff = _sample_triangular_or_fixed(rng, grid_range, n_iterations)
    water_cost = _sample_triangular_or_fixed(rng, water_range, n_iterations)

    # 2. Vectorized LCOH evaluation across all iterations
    sim = compute_lcoh_inr_per_kg(
        pv_capacity_mw=pv_capacity_mw,
        elec_capacity_mw=elec_capacity_mw,
        h2_solar_kg_yr=h2_solar_kg,
        elec_capex_usd_kw=elec_capex_usd,
        pv_capex_inr_kw=pv_capex_inr,
        discount_rate=discount_rate,
        elec_om_frac=elec_om,
        pv_om_frac=pv_om,
        grid_tariff_inr_kwh=grid_tariff,
        water_cost_inr_liter=water_cost,
        target_utilization_cf=target_utilization_cf,
        water_liters_per_kg=econ_cfg.water_liters_per_kg_h2,
        project_years=econ_cfg.project_lifetime_years,
        usd_to_inr=USD_TO_INR,
    )

    lcoh_arr = sim["lcoh_inr_kg"]
    p10, p50, p90 = np.percentile(lcoh_arr, [10, 50, 90])

    # 3. Deterministic P50 component cost breakdown (INR / kg H2)
    h2_tot_kg_arr = sim["h2_total_tonnes_yr"] * 1000.0
    capex_share = float(np.median(sim["annualized_capex_inr"] / h2_tot_kg_arr))
    om_share = float(np.median(sim["annual_om_inr"] / h2_tot_kg_arr))
    grid_share = float(np.median(sim["annual_grid_cost_inr"] / h2_tot_kg_arr))
    water_share = float(np.median(sim["annual_water_cost_inr"] / h2_tot_kg_arr))

    # 4. NGHM Policy Benchmarks
    bid_ref = NGHM_BENCHMARKS["current_india_bid_inr_kg"]
    orf_high = NGHM_BENCHMARKS["orf_2030_estimate_inr_kg"][1]
    prob_beat_bid = float(np.mean(lcoh_arr <= bid_ref) * 100.0)
    prob_reach_orf = float(np.mean(lcoh_arr <= orf_high) * 100.0)

    # 5. Sensitivity Analysis via Spearman Rank Correlation (Subphase 5.4)
    candidate_inputs = [
        ("Open-Access Electricity Tariff (INR/kWh)", grid_tariff),
        ("Electrolyzer CAPEX ($/kW)", elec_capex_usd),
        ("Discount Rate (WACC %)", discount_rate),
        ("Solar PV CAPEX (INR/kW)", pv_capex_inr),
        ("Solar H2 Weather Yield (P10-P90)", h2_solar_kg),
        ("Industrial Water Tariff (INR/L)", water_cost),
    ]
    raw_rhos: List[Tuple[str, float]] = []
    for label, arr in candidate_inputs:
        if np.std(arr) > 1e-12:
            rho, _ = spearmanr(arr, lcoh_arr)
            rho_val = 0.0 if np.isnan(rho) else float(rho)
        else:
            rho_val = 0.0
        raw_rhos.append((label, rho_val))

    sq_sum = sum(r ** 2 for _, r in raw_rhos) or 1.0
    drivers = [
        asdict(
            SensitivityDriver(
                parameter=label,
                spearman_rho=round(rho_val, 3),
                variance_share_pct=round((rho_val ** 2) / sq_sum * 100.0, 1),
                direction="Increases Cost" if rho_val >= 0 else "Lowers Cost",
            )
        )
        for label, rho_val in sorted(raw_rhos, key=lambda x: abs(x[1]), reverse=True)
    ]

    # 6. Histogram distribution (15 bins) for React Recharts plotting
    counts, bin_edges = np.histogram(lcoh_arr, bins=15)
    mode_label = "Hybrid Solar + Open-Access RE" if target_utilization_cf > 0.0 else "Dedicated Off-Grid Solar-Only"

    return MonteCarloLCOHSummary(
        hub_id=hub_id,
        state_name=tariffs.state_name,
        discom_region=tariffs.discom_region,
        operation_mode=mode_label,
        n_iterations=n_iterations,
        target_utilization_cf=target_utilization_cf,
        h2_p50_tonnes_yr=round(float(np.median(sim["h2_total_tonnes_yr"])), 2),
        solar_share_pct=round(float(np.median(sim["solar_h2_share_pct"])), 1),
        lcoh_p10_inr_kg=round(float(p10), 2),
        lcoh_p50_inr_kg=round(float(p50), 2),
        lcoh_p90_inr_kg=round(float(p90), 2),
        lcoh_mean_inr_kg=round(float(np.mean(lcoh_arr)), 2),
        lcoh_std_inr_kg=round(float(np.std(lcoh_arr)), 2),
        lcoh_p50_usd_kg=round(float(p50 / USD_TO_INR), 2),
        prob_beat_current_bid_pct=round(prob_beat_bid, 1),
        prob_reach_orf_2030_pct=round(prob_reach_orf, 1),
        co2_avoided_p50_tonnes_yr=round(float(np.median(sim["co2_avoided_tonnes_yr"])), 1),
        cost_breakdown_p50_inr_kg={
            "capex_inr_kg": round(capex_share, 2),
            "om_inr_kg": round(om_share, 2),
            "grid_power_inr_kg": round(grid_share, 2),
            "water_inr_kg": round(water_share, 2),
        },
        sensitivity_drivers=drivers,
        histogram_bins=[round(float(b), 1) for b in bin_edges],
        histogram_counts=[int(c) for c in counts],
    )


def run_phase5_all_hubs(n_iterations: int = 1500) -> Dict:
    """
    Runs the complete Phase 5 Monte Carlo Techno-Economic Benchmark across all 4 hubs
    using Phase 4 physical hydrogen yields, comparing Hybrid Firming vs Off-Grid Solar-Only.
    """
    physics_path = PROCESSED_DIR / "phase4_physics_summary.json"
    if not physics_path.exists():
        raise FileNotFoundError(f"Missing {physics_path}. Run Phase 4 (`src.physics.hydrogen_yield`) first.")

    with open(physics_path, "r", encoding="utf-8") as f:
        phase4_data = json.load(f)

    print("=" * 98)
    print(f"H2-Grid India: Phase 5 Techno-Economic & Monte Carlo Simulation ({n_iterations:,} Iterations/Hub)")
    print("=" * 98)

    hybrid_results: Dict[str, Dict] = {}
    solar_only_results: Dict[str, Dict] = {}

    for hub in HUBS:
        p4 = phase4_data[hub]
        h2_p10, h2_p50, h2_p90 = p4["h2_p10_tonnes_yr"], p4["h2_p50_tonnes_yr"], p4["h2_p90_tonnes_yr"]
        plant_mw = p4["plant_capacity_mw"]

        # Mode A: Hybrid Solar + State Open-Access Green Grid Firming (55% Plant Utilization)
        res_hybrid = run_monte_carlo_lcoh(
            hub_id=hub,
            h2_p10_tonnes_yr=h2_p10,
            h2_p50_tonnes_yr=h2_p50,
            h2_p90_tonnes_yr=h2_p90,
            pv_capacity_mw=plant_mw,
            elec_capacity_mw=plant_mw,
            n_iterations=n_iterations,
            target_utilization_cf=0.55,
        )
        hybrid_results[hub] = asdict(res_hybrid)

        # Mode B: Dedicated Off-Grid Solar-Only (0% Grid Purchase)
        res_solar = run_monte_carlo_lcoh(
            hub_id=hub,
            h2_p10_tonnes_yr=h2_p10,
            h2_p50_tonnes_yr=h2_p50,
            h2_p90_tonnes_yr=h2_p90,
            pv_capacity_mw=plant_mw,
            elec_capacity_mw=plant_mw,
            n_iterations=n_iterations,
            target_utilization_cf=0.0,
        )
        solar_only_results[hub] = asdict(res_solar)

        top_driver = res_hybrid.sensitivity_drivers[0]
        print(f"\n>>> Hub: {hub.upper()} ({res_hybrid.state_name} | {res_hybrid.discom_region})")
        print(
            f"    [Hybrid 55% CF] LCOH P10/P50/P90: Rs {res_hybrid.lcoh_p10_inr_kg:.1f} / "
            f"Rs {res_hybrid.lcoh_p50_inr_kg:.1f} (${res_hybrid.lcoh_p50_usd_kg:.2f}) / "
            f"Rs {res_hybrid.lcoh_p90_inr_kg:.1f} per kg"
        )
        print(
            f"    [Policy & CO2]  P(LCOH <= Rs 397 Bid) = {res_hybrid.prob_beat_current_bid_pct:.1f}% | "
            f"CO2 Avoided = {res_hybrid.co2_avoided_p50_tonnes_yr:,.0f} t/yr"
        )
        print(
            f"    [Top Driver]    {top_driver['parameter']} ({top_driver['variance_share_pct']}% of cost variance)"
        )
        print(
            f"    [Solar-Only]    LCOH P50 = Rs {res_solar.lcoh_p50_inr_kg:.1f}/kg "
            f"(higher due to ~14% standalone solar utilization)"
        )

    print("\n" + "=" * 98)
    print(f"{'Hub (State)':<24} | {'Hybrid P10/P50/P90 (INR/kg)':<29} | {'Beat Rs 397?':<12} | {'Solar-Only P50':<14} | {'CO2 Saved':<10}")
    print("-" * 98)
    for hub in HUBS:
        h = hybrid_results[hub]
        s = solar_only_results[hub]
        band = f"Rs {h['lcoh_p10_inr_kg']:.0f} / {h['lcoh_p50_inr_kg']:.0f} / {h['lcoh_p90_inr_kg']:.0f}"
        label = f"{hub.capitalize()} ({h['state_name'][:3]})"
        print(
            f"{label:<24} | {band:<29} | {h['prob_beat_current_bid_pct']:<10.1f}% | "
            f"Rs {s['lcoh_p50_inr_kg']:<11.0f} | {h['co2_avoided_p50_tonnes_yr']:,.0f} t"
        )
    print("=" * 98)

    output_payload = {
        "benchmarks": NGHM_BENCHMARKS,
        "usd_to_inr": USD_TO_INR,
        "n_iterations": n_iterations,
        "hybrid_open_access_55pct_cf": hybrid_results,
        "dedicated_solar_only": solar_only_results,
    }
    summary_path = PROCESSED_DIR / "phase5_economics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"[SUCCESS] Saved Phase 5 Economics Summary -> {summary_path}")
    return output_payload


if __name__ == "__main__":
    run_phase5_all_hubs(n_iterations=1500)
