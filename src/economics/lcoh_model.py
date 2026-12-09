# H2-Grid India: Subphases 5.1 & 5.5 — Core LCOH, CRF & Carbon Offset Engine
# Formulates Capital Recovery Factor (CRF) and Levelized Cost of Hydrogen (LCOH in INR/kg).
# Supports both Dedicated Off-Grid Solar and Hybrid Solar + Open-Access RE Grid Firming.
# Computes lifecycle CO2 emissions avoided versus conventional SMR grey hydrogen.

from typing import Dict, Union

import numpy as np

from src.economics.india_tariffs import NGHM_BENCHMARKS, USD_TO_INR

ArrayOrFloat = Union[float, np.ndarray]


def compute_crf(discount_rate: ArrayOrFloat, project_years: int = 20) -> ArrayOrFloat:
    """
    Computes Capital Recovery Factor:
        CRF = d * (1 + d)^n / [(1 + d)^n - 1]
    """
    d = np.asarray(discount_rate, dtype=np.float64)
    factor = (1.0 + d) ** project_years
    crf = np.where(d > 0.0, (d * factor) / (factor - 1.0), 1.0 / project_years)
    return float(crf) if np.isscalar(discount_rate) else crf


def compute_lcoh_inr_per_kg(
    pv_capacity_mw: float,
    elec_capacity_mw: float,
    h2_solar_kg_yr: ArrayOrFloat,
    elec_capex_usd_kw: ArrayOrFloat,
    pv_capex_inr_kw: ArrayOrFloat,
    discount_rate: ArrayOrFloat,
    elec_om_frac: ArrayOrFloat,
    pv_om_frac: ArrayOrFloat,
    grid_tariff_inr_kwh: ArrayOrFloat,
    water_cost_inr_liter: ArrayOrFloat,
    target_utilization_cf: float = 0.55,
    firming_sec_kwh_kg: float = 58.0,
    water_liters_per_kg: float = 15.0,
    project_years: int = 20,
    usd_to_inr: float = USD_TO_INR,
) -> Dict[str, ArrayOrFloat]:
    """
    Vectorized LCOH calculation matching Dossier v2 Section 8:
        LCOH = [I_total * CRF + C_OM + E_grid * P_tariff + V_water * C_water] / H2_annual

    Returns dictionary containing LCOH (INR/kg & USD/kg), annualized cost components,
    total H2 output, grid energy fraction, and CO2 avoided (tonnes/yr).
    """
    pv_kw = pv_capacity_mw * 1000.0
    elec_kw = elec_capacity_mw * 1000.0

    # 1. Total Capital Investment (I_total in INR)
    capex_elec_inr = elec_kw * np.asarray(elec_capex_usd_kw, dtype=np.float64) * usd_to_inr
    capex_pv_inr = pv_kw * np.asarray(pv_capex_inr_kw, dtype=np.float64)
    i_total_inr = capex_elec_inr + capex_pv_inr

    # 2. Annualized CAPEX via CRF & Annual O&M
    crf = compute_crf(discount_rate, project_years=project_years)
    annualized_capex_inr = i_total_inr * crf
    annual_om_inr = (capex_elec_inr * np.asarray(elec_om_frac, dtype=np.float64)) + (
        capex_pv_inr * np.asarray(pv_om_frac, dtype=np.float64)
    )

    # 3. Annual Hydrogen Output & Open-Access RE Grid Firming
    h2_solar = np.asarray(h2_solar_kg_yr, dtype=np.float64)
    h2_max_rated_kg = (elec_kw * 8760.0) / firming_sec_kwh_kg
    h2_target_kg = h2_max_rated_kg * max(target_utilization_cf, 0.0)

    h2_grid_kg = np.maximum(h2_target_kg - h2_solar, 0.0)
    h2_total_kg = h2_solar + h2_grid_kg

    e_grid_kwh = h2_grid_kg * firming_sec_kwh_kg
    annual_grid_cost_inr = e_grid_kwh * np.asarray(grid_tariff_inr_kwh, dtype=np.float64)

    # 4. Industrial Water Cost
    water_liters_yr = h2_total_kg * water_liters_per_kg
    annual_water_cost_inr = water_liters_yr * np.asarray(water_cost_inr_liter, dtype=np.float64)

    # 5. Total Annual Cost & LCOH
    total_annual_cost_inr = annualized_capex_inr + annual_om_inr + annual_grid_cost_inr + annual_water_cost_inr
    lcoh_inr_kg = total_annual_cost_inr / np.maximum(h2_total_kg, 1e-6)
    lcoh_usd_kg = lcoh_inr_kg / usd_to_inr

    # 6. Avoided CO2 Emissions (tonnes/yr) vs Grey SMR Hydrogen (10 kg CO2 / kg H2)
    co2_avoided_tonnes_yr = (h2_total_kg * NGHM_BENCHMARKS["grey_h2_co2_kg_per_kg_h2"]) / 1000.0
    solar_share_pct = (h2_solar / np.maximum(h2_total_kg, 1e-6)) * 100.0

    result = {
        "lcoh_inr_kg": lcoh_inr_kg,
        "lcoh_usd_kg": lcoh_usd_kg,
        "h2_total_tonnes_yr": h2_total_kg / 1000.0,
        "solar_h2_share_pct": solar_share_pct,
        "annualized_capex_inr": annualized_capex_inr,
        "annual_om_inr": annual_om_inr,
        "annual_grid_cost_inr": annual_grid_cost_inr,
        "annual_water_cost_inr": annual_water_cost_inr,
        "total_annual_cost_inr": total_annual_cost_inr,
        "co2_avoided_tonnes_yr": co2_avoided_tonnes_yr,
    }

    if np.isscalar(h2_solar_kg_yr) and np.isscalar(elec_capex_usd_kw):
        return {k: float(v) for k, v in result.items()}
    return result
