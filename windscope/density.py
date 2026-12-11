"""Air density at hub height.

Ideal gas:  rho = p / (R_d * T)  with R_d = 287.058 J/(kg K)
If pressure is not measured, use the barometric formula from site elevation.
Temperature is moved to hub height with the standard lapse rate (-6.5 K/km).
"""
from __future__ import annotations

import numpy as np

R_DRY = 287.058
G = 9.80665
LAPSE = -0.0065


def ideal_gas(pressure_pa, temperature_k):
    return np.asarray(pressure_pa) / (R_DRY * np.asarray(temperature_k)) if not hasattr(pressure_pa, "index") \
        else pressure_pa / (R_DRY * temperature_k)


def temperature_at(t_k, h_from: float, h_to: float):
    return t_k + LAPSE * (h_to - h_from)


def pressure_at(p_pa, t_k, h_from: float, h_to: float):
    """Hypsometric shift of pressure between two heights (isothermal over the gap)."""
    return p_pa * np.exp(-G * (h_to - h_from) / (R_DRY * t_k))


def standard_pressure_at_elevation(elev_m: float) -> float:
    """ISA pressure at elevation, Pa."""
    return 101325.0 * (1 + LAPSE * elev_m / 288.15) ** (-G / (R_DRY * LAPSE))


def hub_density(t_c, h_t: float, hub_height: float, p_hpa=None, h_p: float | None = None,
                site_elevation: float = 0.0):
    """Density at hub height from measured T (and P if available)."""
    t_k = t_c + 273.15
    t_hub = temperature_at(t_k, h_t, hub_height)
    if p_hpa is not None:
        p_hub = pressure_at(p_hpa * 100.0, t_k, h_p if h_p is not None else h_t, hub_height)
    else:
        p_hub = standard_pressure_at_elevation(site_elevation + hub_height)
    return ideal_gas(p_hub, t_hub)
