"""Power curves: loading, interpolation, air density correction.

A power curve is a (wind speed, power kW) table at reference density 1.225.
Between points we interpolate linearly, below cut-in and above cut-out the
output is zero (same convention as windpowerlib, so results are comparable).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

RHO_REF = 1.225


@dataclass
class PowerCurve:
    name: str
    ws: np.ndarray        # m/s
    power_kw: np.ndarray  # kW
    rotor_diameter: float | None = None
    rated_kw: float | None = None

    def __post_init__(self):
        order = np.argsort(self.ws)
        self.ws = np.asarray(self.ws, float)[order]
        self.power_kw = np.asarray(self.power_kw, float)[order]
        if self.rated_kw is None:
            self.rated_kw = float(self.power_kw.max())

    @property
    def cut_in(self) -> float:
        return float(self.ws[np.argmax(self.power_kw > 0)])

    @property
    def cut_out(self) -> float:
        return float(self.ws[np.nonzero(self.power_kw > 0)[0][-1]])

    def power(self, v) -> np.ndarray:
        return np.interp(np.asarray(v, float), self.ws, self.power_kw, left=0.0, right=0.0)

    def cp(self) -> np.ndarray:
        """Power coefficient implied by the curve: P / (0.5 rho A v^3)."""
        if not self.rotor_diameter:
            raise ValueError("rotor_diameter needed for Cp")
        area = np.pi * (self.rotor_diameter / 2) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.ws > 0, self.power_kw * 1e3 / (0.5 * RHO_REF * area * self.ws ** 3), 0)


def load_curve(path: str | Path, name: str | None = None, rotor_diameter: float | None = None) -> PowerCurve:
    """Speed and power columns from CSV, text or Excel. Names are matched loosely, title rows are skipped, MW and W become kW."""
    t = curve_table(path)
    return PowerCurve(name or Path(path).stem, t["ws"].values, t["power_kw"].values, rotor_diameter)


def curve_table(source) -> pd.DataFrame:
    """Columns ws (m/s), power_kw and, when present, ct."""
    from .ingest.mast_file import _bytes, decode
    b, name = _bytes(source)
    if b[:4] in (b"PK\x03\x04", b"\xd0\xcf\x11\xe0"):
        import io
        sheets = pd.read_excel(io.BytesIO(b), header=None, sheet_name=None)
        order = sorted(sheets, key=lambda n: "power" not in str(n).lower())        # a 'Power Curve' sheet first
        grids = [sheets[n].astype(object).where(sheets[n].notna(), "").astype(str).values.tolist() for n in order]
    else:
        lines = [l for l in decode(b).splitlines() if l.strip()]
        sep = max("\t;,", key=lambda s: sum(s in l for l in lines))
        grids = [[l.split(sep) for l in lines]]
    for rows in grids:
        for i, r in enumerate(rows[:40]):
            names = [str(c).strip().strip('"').lower() for c in r]
            w = next((j for j, c in enumerate(names) if re.match(r"(ws|wind|speed|v\b|v[ _\[(])", c)), None)
            p = next((j for j, c in enumerate(names) if j != w and re.match(r"(p\b|p[ _\[(]|power)", c)), None)
            if w is None or p is None:
                continue
            ct = next((j for j, c in enumerate(names) if re.match(r"(ct|cₜ|thrust)", c)), None)
            use = {"ws": w, "power_kw": p, **({"ct": ct} if ct is not None else {})}
            num = lambda x: str(x).strip().strip('"').replace(",", ".")
            t = pd.DataFrame({k: pd.to_numeric([num(x[j]) if len(x) > j else "" for x in rows[i + 1:]], errors="coerce")
                              for k, j in use.items()}).dropna(subset=["ws", "power_kw"])
            if len(t) < 3:
                continue
            top = t["power_kw"].max()
            if top < 100:                 # no utility turbine is rated below 100 kW, so this is MW
                t["power_kw"] *= 1000
            elif top > 50000:             # and none above 50 MW, so this is W
                t["power_kw"] /= 1000
            return t.reset_index(drop=True)
    raise ValueError(f"No power curve found in {name}. It needs a column for wind speed and one for power, with a header row.")


def from_windpowerlib(turbine_type: str) -> PowerCurve:
    """Load a curve from windpowerlib's bundled OEDB turbine library (W -> kW)."""
    from windpowerlib import WindTurbine
    t = WindTurbine(hub_height=100, turbine_type=turbine_type)
    pc = t.power_curve
    return PowerCurve(turbine_type, pc["wind_speed"].values, pc["value"].values / 1e3,
                      rotor_diameter=t.rotor_diameter, rated_kw=t.nominal_power / 1e3)


def iec_density_correction(v, rho, rho_ref: float = RHO_REF):
    """IEC 61400-12-1 (pitch-regulated): normalise speed, v_n = v (rho/rho_ref)^(1/3).

    Feed the normalised speed into the reference curve. This is the
    textbook method and what you see in power performance tests.
    """
    return np.asarray(v) * (np.asarray(rho) / rho_ref) ** (1 / 3)


def _windpro_exponent(v_std):
    """Variable exponent from Svenningsen (EMD 2010), used by WindPRO and windpowerlib."""
    v_std = np.asarray(v_std, float)
    return np.where(v_std <= 7.5, 1 / 3, np.where(v_std >= 12.5, 2 / 3, v_std / 15 - 1 / 6))


def windpro_density_power(v, pc: PowerCurve, rho) -> np.ndarray:
    """Site power with the variable-exponent correction.

    The curve's speeds are shifted per record: v_site = v_std (rho_ref/rho)^p(v_std),
    then the original power values are interpolated on the shifted speeds.
    Above rated the exponent grows so the curve is not over-corrected.
    """
    v = np.atleast_1d(np.asarray(v, float))
    rho = np.broadcast_to(np.asarray(rho, float), v.shape)
    p = _windpro_exponent(pc.ws)
    out = np.empty_like(v)
    for i, (vi, ri) in enumerate(zip(v, rho)):
        ws_site = pc.ws * (RHO_REF / ri) ** p
        out[i] = np.interp(vi, ws_site, pc.power_kw, left=0.0, right=0.0)
    return out


def density_corrected_power(v, pc: PowerCurve, rho, method: str = "iec") -> np.ndarray:
    if method == "iec":
        return pc.power(iec_density_correction(v, rho))
    if method == "windpro":
        return windpro_density_power(v, pc, rho)
    raise ValueError(method)
