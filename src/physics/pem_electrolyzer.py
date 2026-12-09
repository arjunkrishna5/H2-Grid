# H2-Grid India: Subphases 4.2, 4.3 & 4.4 — PEM Electrolyzer Digital Twin
# Implements non-linear cell polarization V_cell (Ulleberg 2003 / Marangio et al. 2009 lineage).
# Models dynamic Faraday current efficiency (eta_F) capturing low-load gas crossover losses.
# Enforces auxiliary BoP loads, 10% minimum LFL safety cutoff, curtailment, and cold-start ramps.

from dataclasses import dataclass
from typing import Dict, Union

import numpy as np

# Fundamental electrochemical constants (CODATA)
FARADAY_CONSTANT_C_MOL = 96485.33212  # F [C/mol]
ELECTRONS_PER_MOL_H2 = 2.0            # z = 2
MOLAR_MASS_H2_KG_MOL = 2.01588e-3     # M_H2 [kg/mol]
HHV_H2_KWH_PER_KG = 39.41             # Higher Heating Value of H2 [kWh/kg]

# Baseline Egypt paper flat-efficiency constant (Allam et al., 2026)
BASELINE_FLAT_EFFICIENCY = 0.75


@dataclass(frozen=True)
class ElectrolyzerConfig:
    """
    Electrolyzer stack configuration grounded in published peer-reviewed constants:
      - Polarization & Faraday coefficients: Ulleberg (2003), Int. J. Hydrogen Energy 28:21-33.
      - Standard thermodynamic reversible potential: Marangio, Santarelli & Cali (2009).
    """
    rated_capacity_mw: float = 10.0     # Nameplate electrolyzer electrical capacity (MW)
    operating_temp_c: float = 65.0      # Nominal PEM stack operating temperature (deg C)
    cell_area_m2: float = 0.25          # Active electrode surface area per cell (m^2)
    rated_current_density_a_m2: float = 5000.0  # Nominal rated current density (0.5 A/cm^2)

    # Reversible voltage parameters (V_rev(T) = v_rev_std - k_rev * (T - 25))
    v_rev_std_v: float = 1.229          # Standard thermodynamic potential at 25 deg C [V]
    k_rev_v_per_c: float = 0.00085      # Temperature coefficient of reversible voltage [V/deg C]

    # Ulleberg (2003) ohmic resistance coefficients [Ohm*m^2, Ohm*m^2/deg C]
    r1: float = 8.05e-5
    r2: float = -2.50e-7

    # Ulleberg (2003) electrode activation overvoltage coefficients [V, m^2/A, m^2*C/A, m^2*C^2/A]
    s: float = 0.185
    t1: float = 1.002
    t2: float = 8.424
    t3: float = 247.3

    # Ulleberg (2003) Faraday efficiency crossover parameters (J in mA/cm^2)
    f1_ma2_cm4: float = 250.0           # Crossover leakage term [(mA/cm^2)^2]
    f2_asymptotic: float = 0.98         # Maximum asymptotic current efficiency [-]

    # Operational & health protection rules (Subphase 4.4)
    min_load_fraction: float = 0.10     # Safe minimum load (10% of nameplate) to avoid H2 crossover LFL
    aux_load_fraction: float = 0.04     # Parasitic BoP auxiliary load when stack is ON (4% of rated MW)
    cold_start_penalty: float = 0.15    # 15% warm-up efficiency loss during cold-start transition hour

    @property
    def rated_current_a(self) -> float:
        """Maximum continuous stack current [A] per series-equivalent cell string."""
        return self.rated_current_density_a_m2 * self.cell_area_m2

    @property
    def rated_power_kw(self) -> float:
        """Nameplate electrical input capacity [kW]."""
        return self.rated_capacity_mw * 1000.0

    @property
    def min_input_power_kw(self) -> float:
        """Minimum PV input power [kW] required to wake up stack safely."""
        return self.rated_power_kw * self.min_load_fraction


def compute_reversible_voltage(temp_c: float, config: ElectrolyzerConfig = ElectrolyzerConfig()) -> float:
    """Computes thermodynamic reversible cell voltage V_rev(T) [V]."""
    return config.v_rev_std_v - config.k_rev_v_per_c * (temp_c - 25.0)


def compute_cell_voltage(
    current_a: Union[float, np.ndarray],
    temp_c: float = 65.0,
    config: ElectrolyzerConfig = ElectrolyzerConfig(),
) -> Union[float, np.ndarray]:
    """
    Evaluates the non-linear polarization curve (Subphase 4.2):
        V_cell(I, T) = V_rev(T) + (r1 + r2*T)*(I/A) + s*log10((t1 + t2/T + t3/T^2)*(I/A) + 1)
    """
    i_arr = np.maximum(np.asarray(current_a, dtype=np.float64), 0.0)
    j_a_m2 = i_arr / config.cell_area_m2

    v_rev = compute_reversible_voltage(temp_c, config)
    v_ohm = (config.r1 + config.r2 * temp_c) * j_a_m2
    t_coeff = config.t1 + (config.t2 / temp_c) + (config.t3 / (temp_c ** 2))
    v_act = config.s * np.log10(np.maximum(t_coeff * j_a_m2 + 1.0, 1.0))

    v_cell = np.where(i_arr > 0.0, v_rev + v_ohm + v_act, 0.0)
    return float(v_cell) if np.isscalar(current_a) else v_cell


def compute_faraday_efficiency(
    current_a: Union[float, np.ndarray],
    config: ElectrolyzerConfig = ElectrolyzerConfig(),
) -> Union[float, np.ndarray]:
    """
    Computes dynamic Faraday current efficiency eta_F (Subphase 4.3):
        eta_F = (J_mA^2 / (f1 + J_mA^2)) * f2
    where J_mA is current density in mA/cm^2 (1 A/m^2 = 0.1 mA/cm^2).
    """
    i_arr = np.maximum(np.asarray(current_a, dtype=np.float64), 0.0)
    j_ma_cm2 = (i_arr / config.cell_area_m2) * 0.1
    j_sq = j_ma_cm2 ** 2

    eta_f = np.where(i_arr > 0.0, (j_sq / (config.f1_ma2_cm4 + j_sq)) * config.f2_asymptotic, 0.0)
    return float(eta_f) if np.isscalar(current_a) else eta_f


def calculate_stack_cell_count(config: ElectrolyzerConfig = ElectrolyzerConfig()) -> int:
    """Computes total number of electrolytic cells sized to rated_capacity_mw at nominal J_rated."""
    v_rated = compute_cell_voltage(config.rated_current_a, config.operating_temp_c, config)
    power_per_cell_w = v_rated * config.rated_current_a
    return int(round((config.rated_power_kw * 1000.0) / power_per_cell_w))


def solve_stack_current_from_power(
    p_stack_kw: np.ndarray,
    n_cells: int,
    config: ElectrolyzerConfig = ElectrolyzerConfig(),
    n_iter: int = 35,
) -> np.ndarray:
    """
    Vectorized binary-search solver inverting P_stack = N_cells * I * V_cell(I, T)
    to find exact operating current I [A] for all hours simultaneously.
    """
    p_watts = np.maximum(np.asarray(p_stack_kw, dtype=np.float64), 0.0) * 1000.0
    active_mask = p_watts > 0.0

    low = np.zeros_like(p_watts)
    high = np.full_like(p_watts, config.rated_current_a * 1.25)

    for _ in range(n_iter):
        mid = 0.5 * (low + high)
        v_mid = compute_cell_voltage(mid, config.operating_temp_c, config)
        p_mid = n_cells * mid * v_mid
        low = np.where(p_mid < p_watts, mid, low)
        high = np.where(p_mid >= p_watts, mid, high)

    i_sol = np.where(active_mask, 0.5 * (low + high), 0.0)
    return i_sol


def simulate_electrolyzer_hourly(
    p_pv_kw: np.ndarray,
    config: ElectrolyzerConfig = ElectrolyzerConfig(),
) -> Dict[str, np.ndarray]:
    """
    Simulates hourly PEM electrolyzer operation across an array of PV power inputs [kW]:
      1. Applies 10% minimum load cutoff & rated capacity cap (Subphase 4.4).
      2. Deducts parasitic auxiliary BoP power (pumps/cooling) when active (Subphase 4.4).
      3. Solves non-linear polarization voltage V_cell (Subphase 4.2).
      4. Computes dynamic Faraday efficiency eta_F (Subphase 4.3).
      5. Applies cold-start warm-up penalty on OFF -> ON transitions (Subphase 4.4).
      6. Calculates hourly green hydrogen yield [kg/hr] and baseline flat-formula comparison.
    """
    p_in = np.maximum(np.asarray(p_pv_kw, dtype=np.float64), 0.0)
    n_cells = calculate_stack_cell_count(config)

    # 1. Operational health cutoff (OFF if below min_load_fraction) & cap at rated capacity
    is_active = p_in >= config.min_input_power_kw
    p_capped_kw = np.where(is_active, np.minimum(p_in, config.rated_power_kw), 0.0)
    p_curtailed_kw = np.where(is_active & (p_in > config.rated_power_kw), p_in - config.rated_power_kw, 0.0)

    # 2. Deduct parasitic auxiliary loads when stack is running
    aux_kw = np.where(is_active, config.rated_power_kw * config.aux_load_fraction, 0.0)
    p_stack_kw = np.maximum(p_capped_kw - aux_kw, 0.0)

    # 3. Solve non-linear V-I polarization physics
    current_a = solve_stack_current_from_power(p_stack_kw, n_cells, config=config)
    v_cell_v = compute_cell_voltage(current_a, config.operating_temp_c, config=config)
    eta_f = compute_faraday_efficiency(current_a, config=config)

    # 4. Cold-start ramp penalty on hours transitioning from OFF -> ON
    prev_active = np.roll(is_active, 1)
    prev_active[0] = False
    is_cold_start = is_active & (~prev_active)
    ramp_factor = np.where(is_cold_start, 1.0 - config.cold_start_penalty, 1.0)

    # 5. Faraday's Law mass conversion: m_dot_H2 [kg/hr]
    molar_rate_mol_s = (n_cells * current_a) / (ELECTRONS_PER_MOL_H2 * FARADAY_CONSTANT_C_MOL)
    h2_kg_hr = eta_f * molar_rate_mol_s * MOLAR_MASS_H2_KG_MOL * 3600.0 * ramp_factor

    # 6. Specific Energy Consumption [kWh / kg H2] (avoid division by zero when idle)
    sec_kwh_kg = np.where(h2_kg_hr > 0.0, p_capped_kw / np.maximum(h2_kg_hr, 1e-9), 0.0)

    # 7. Baseline flat-efficiency formula (Allam et al., 2026: 75% flat, no aux/cutoff/cold-start)
    h2_baseline_flat_kg_hr = (p_in * BASELINE_FLAT_EFFICIENCY) / HHV_H2_KWH_PER_KG

    return {
        "n_cells": np.full(len(p_in), n_cells, dtype=np.int32),
        "is_active": is_active,
        "is_cold_start": is_cold_start,
        "p_pv_kw": p_in,
        "p_stack_kw": p_stack_kw,
        "p_curtailed_kw": p_curtailed_kw,
        "current_a": current_a,
        "v_cell_v": v_cell_v,
        "eta_faraday": eta_f,
        "h2_kg_hr": h2_kg_hr,
        "sec_kwh_kg": sec_kwh_kg,
        "h2_baseline_flat_kg_hr": h2_baseline_flat_kg_hr,
    }
