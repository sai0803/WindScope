"""Longitude/latitude to UTM (WGS84), Krueger series to third order: under a millimetre inside a zone."""
from __future__ import annotations

import numpy as np

A, F = 6378137.0, 1 / 298.257223563
K0, E0, N0_SOUTH = 0.9996, 500000.0, 10000000.0


def utm_zone(lon, lat) -> tuple[int, str]:
    """One zone for a whole site, from its centre, so a site on a zone border is not split."""
    lon, lat = float(np.mean(lon)), float(np.mean(lat))
    return int((lon + 180) // 6) % 60 + 1, "N" if lat >= 0 else "S"


def to_utm(lon, lat, zone: int | None = None, hemisphere: str | None = None):
    """(easting, northing, '44N') in metres."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    z, h = utm_zone(lon, lat)
    z, h = zone or z, hemisphere or h
    n = F / (2 - F)
    r = A / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    alpha = (n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16, 13 * n ** 2 / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240)
    phi, dl = np.radians(lat), np.radians(lon - (z * 6 - 183))
    c = 2 * np.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(phi)) - c * np.arctanh(c * np.sin(phi)))   # tangent of the conformal latitude
    xi, eta = np.arctan2(t, np.cos(dl)), np.arctanh(np.sin(dl) / np.sqrt(1 + t ** 2))
    x = eta + sum(a * np.cos(2 * j * xi) * np.sinh(2 * j * eta) for j, a in enumerate(alpha, 1))
    y = xi + sum(a * np.sin(2 * j * xi) * np.cosh(2 * j * eta) for j, a in enumerate(alpha, 1))
    return E0 + K0 * r * x, (N0_SOUTH if h == "S" else 0) + K0 * r * y, f"{z}{h}"
