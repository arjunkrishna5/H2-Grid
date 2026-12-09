# H2-Grid India: Subphase 5.2 — Indian State Tariffs, CAPEX & Policy Benchmarks
# Parameterizes state-specific open-access tariffs and water costs for all 4 hub states.
# Stores literature-grounded CAPEX, OPEX, and discount rate ranges from Dossier v2 Sec. 8.
# Provides verified 2026 Indian competitive bid and 2030 NGHM policy target benchmarks.

from dataclasses import dataclass
from typing import Dict, Tuple

# Currency conversion benchmark (consistent with Dossier Sec. 3.2: ~Rs 397/kg = ~$4.5-4.6/kg)
USD_TO_INR = 86.0

# Citable Policy & Market Benchmarks (Dossier v2 Section 8 & Section 15)
NGHM_BENCHMARKS = {
    "current_india_bid_inr_kg": 397.0,          # BusinessToday / SECI refinery green H2 bid (~$4.5/kg)
    "govt_2030_target_inr_kg": (129.0, 172.0),  # Official NGHM 2030 target ($1.50-$2.00/kg @ Rs 86/$)
    "orf_2030_estimate_inr_kg": (258.0, 322.5), # ORF America independent 2030 estimate ($3.00-$3.75/kg)
    "grey_h2_co2_kg_per_kg_h2": 10.0,           # IEA SMR grey hydrogen emission intensity (kg CO2 / kg H2)
}


@dataclass(frozen=True)
class EconomicRangeConfig:
    """Triangular distribution (low, mode, high) ranges for financial & technical inputs."""
    electrolyzer_capex_usd_kw: Tuple[float, float, float] = (500.0, 700.0, 900.0)     # Dossier Sec. 8
    pv_capex_inr_kw: Tuple[float, float, float] = (38000.0, 42000.0, 48000.0)          # Utility solar India (Rs 3.8-4.8 Cr/MW)
    discount_rate: Tuple[float, float, float] = (0.07, 0.085, 0.10)                    # Dossier Sec. 8 (7-10% WACC)
    elec_om_fraction: Tuple[float, float, float] = (0.025, 0.035, 0.045)               # Electrolyzer O&M + stack reserve
    pv_om_fraction: Tuple[float, float, float] = (0.012, 0.015, 0.020)                 # PV plant annual O&M fraction
    project_lifetime_years: int = 20                                                   # Plant economic horizon
    water_liters_per_kg_h2: float = 15.0                                               # Stoichiometric (9L) + RO/cooling


@dataclass(frozen=True)
class HubRegionalTariffs:
    """State-specific Indian open-access electricity tariff and industrial water rates."""
    hub_id: str
    state_name: str
    discom_region: str
    grid_tariff_inr_kwh: Tuple[float, float, float]   # (low, mode, high) within Rs 3.50-5.00/kWh
    water_cost_inr_liter: Tuple[float, float, float]  # (low, mode, high) within Rs 0.05-0.15/L
    water_source_note: str


HUB_REGIONAL_TARIFFS: Dict[str, HubRegionalTariffs] = {
    "bhadla": HubRegionalTariffs(
        hub_id="bhadla",
        state_name="Rajasthan",
        discom_region="JVVNL / RVPNL Open-Access",
        grid_tariff_inr_kwh=(3.50, 3.80, 4.20),
        water_cost_inr_liter=(0.09, 0.12, 0.15),
        water_source_note="Arid canal/RO treatment water tariff",
    ),
    "pavagada": HubRegionalTariffs(
        hub_id="pavagada",
        state_name="Karnataka",
        discom_region="BESCOM / KERC Open-Access",
        grid_tariff_inr_kwh=(3.70, 4.05, 4.50),
        water_cost_inr_liter=(0.07, 0.09, 0.12),
        water_source_note="Deccan semi-arid industrial water supply",
    ),
    "ramanathapuram": HubRegionalTariffs(
        hub_id="ramanathapuram",
        state_name="Tamil Nadu",
        discom_region="TANGEDCO / TNERC Open-Access",
        grid_tariff_inr_kwh=(3.80, 4.15, 4.65),
        water_cost_inr_liter=(0.08, 0.11, 0.14),
        water_source_note="Coastal desalination RO feedwater",
    ),
    "palakkad": HubRegionalTariffs(
        hub_id="palakkad",
        state_name="Kerala",
        discom_region="KSEBL / KSERC Open-Access",
        grid_tariff_inr_kwh=(4.10, 4.55, 5.00),
        water_cost_inr_liter=(0.05, 0.07, 0.09),
        water_source_note="Abundant freshwater industrial tariff",
    ),
}


def get_hub_tariffs(hub_id: str) -> HubRegionalTariffs:
    """Returns regional tariff configuration for a hub (falls back to Pavagada national mid-range)."""
    key = hub_id.lower().strip()
    return HUB_REGIONAL_TARIFFS.get(key, HUB_REGIONAL_TARIFFS["pavagada"])
