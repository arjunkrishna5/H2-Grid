# H2-Grid India: Subphase 4.1 — Photovoltaic Thermal Derating Model
# Computes PV cell operating temperature (T_cell) from irradiance, ambient heat, and wind cooling.
# Calculates real-world DC/AC electrical power output (kW) accounting for silicon thermal losses.
# Implements the standardized IEC NOCT formulation calibrated for Indian utility solar parks.

from dataclasses import dataclass
from typing import Union

import numpy as np

ArrayLike = Union[float, np.ndarray]


@dataclass(frozen=True)
class PVArrayConfig:
    """Configuration parameters for a utility-scale crystalline silicon PV array."""
    capacity_mw: float = 10.0         # Rated DC nameplate capacity (MWp)
    eta_pv: float = 0.21              # Module STC conversion efficiency (21% Mono-PERC)
    eta_pc: float = 0.96              # Inverter / DC-DC power conditioning efficiency (96%)
    noct_c: float = 45.0              # Nominal Operating Cell Temperature (deg C)
    gamma_per_c: float = 0.004        # Silicon thermal power coefficient (0.4%/deg C)
    t_stc_c: float = 25.0             # Standard Test Condition reference temp (deg C)
    wind_cooling_coeff: float = 0.02  # Convective cooling coefficient per m/s wind speed

    @property
    def aperture_area_m2(self) -> float:
        """Effective active solar collection area (m^2) derived from nameplate STC rating."""
        return (self.capacity_mw * 1e6) / (1000.0 * self.eta_pv)


def compute_cell_temperature(
    ghi_wm2: ArrayLike,
    temp_amb_c: ArrayLike,
    wind_speed_ms: ArrayLike = 0.0,
    config: PVArrayConfig = PVArrayConfig(),
    apply_wind_cooling: bool = True,
) -> ArrayLike:
    """
    Calculates PV cell operating temperature T_cell (deg C) via NOCT thermal balance.

    Base formulation (Dossier Sec. 7.1):
        T_cell = T_amb + [(NOCT - 20) / 800] * GHI
    With optional convective wind cooling factor: 1 / (1 + wind_cooling_coeff * WS10M).
    """
    ghi = np.asarray(ghi_wm2, dtype=np.float64)
    t_amb = np.asarray(temp_amb_c, dtype=np.float64)
    noct_rise = ((config.noct_c - 20.0) / 800.0) * np.maximum(ghi, 0.0)

    if apply_wind_cooling:
        wind = np.maximum(np.asarray(wind_speed_ms, dtype=np.float64), 0.0)
        noct_rise = noct_rise / (1.0 + config.wind_cooling_coeff * wind)

    t_cell = t_amb + noct_rise
    return float(t_cell) if np.isscalar(ghi_wm2) and np.isscalar(temp_amb_c) else t_cell


def compute_thermal_derating_factor(
    t_cell_c: ArrayLike,
    config: PVArrayConfig = PVArrayConfig(),
) -> ArrayLike:
    """
    Computes the multiplicative thermal efficiency modifier [1 - gamma * (T_cell - 25)].
    Clamped safely to [0.50, 1.10] to preserve physical bounds at temperature extremes.
    """
    factor = 1.0 - config.gamma_per_c * (np.asarray(t_cell_c, dtype=np.float64) - config.t_stc_c)
    factor = np.clip(factor, 0.50, 1.10)
    return float(factor) if np.isscalar(t_cell_c) else factor


def simulate_pv_power_kw(
    ghi_wm2: ArrayLike,
    temp_amb_c: ArrayLike,
    wind_speed_ms: ArrayLike = 0.0,
    config: PVArrayConfig = PVArrayConfig(),
    apply_wind_cooling: bool = True,
) -> dict:
    """
    Converts solar irradiance (W/m^2) into net conditioned electrical power (kW).

    Returns:
        Dictionary with 't_cell_c', 'derating_factor', 'p_pv_kw', and 'p_pv_ideal_kw' (no thermal loss).
    """
    ghi = np.maximum(np.asarray(ghi_wm2, dtype=np.float64), 0.0)
    t_cell = compute_cell_temperature(
        ghi, temp_amb_c, wind_speed_ms, config=config, apply_wind_cooling=apply_wind_cooling
    )
    derating = compute_thermal_derating_factor(t_cell, config=config)

    # Ideal power at STC temperature (25 deg C) in kW
    area_m2 = config.aperture_area_m2
    p_ideal_kw = (ghi * area_m2 * config.eta_pv * config.eta_pc) / 1000.0
    p_actual_kw = p_ideal_kw * derating

    # Zero out power strictly when irradiance is zero
    zero_mask = ghi <= 0.0
    if np.ndim(p_actual_kw) > 0:
        p_actual_kw[zero_mask] = 0.0
        p_ideal_kw[zero_mask] = 0.0
    elif zero_mask:
        p_actual_kw = 0.0
        p_ideal_kw = 0.0

    return {
        "t_cell_c": t_cell,
        "derating_factor": derating,
        "p_pv_kw": p_actual_kw,
        "p_pv_ideal_kw": p_ideal_kw,
    }
