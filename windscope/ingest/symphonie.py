"""NRG SymphoniePRO Desktop text export reader.

The export header already documents the mast: site coordinates, and for each
channel its type, height, boom bearing, calibration slope and offset. So the
sensor configuration is read, not guessed. That matters because the most
common setup errors in a WRA (wrong height, swapped booms, a vane offset) come
from retyping this information into another tool.

Output: standard-named frame (WS_<h>[_<bearing>], WD_<h>, T_<h>, P_<h>) plus a
SensorConfig table that drives QC, redundant-anemometer merging and exports.
"""
from __future__ import annotations

import io as _io
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

KIND = {"anemometer": "WS", "vane": "WD"}


@dataclass
class Sensor:
    channel: int
    type: str
    description: str = ""
    height: float | None = None
    bearing: float | None = None
    slope: float | None = None
    offset: float | None = None
    units: str = ""
    serial: str = ""
    effective: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def kind(self) -> str:
        t = self.type.lower()
        if t in KIND:
            return KIND[t]
        d = (self.description + " " + self.units).lower()
        if "temp" in d or self.units.upper() == "C":
            return "T"
        if "baro" in d or self.units.lower() in ("mb", "hpa"):
            return "P"
        if "rh" in d or "humid" in d or self.units == "%":
            return "RH"
        return "X"


@dataclass
class MastExport:
    site: dict
    sensors: list[Sensor]
    data: pd.DataFrame            # standard columns, Avg only
    stats: pd.DataFrame           # every raw statistic column, renamed <std>|<stat>
    raw_columns: dict             # standard name -> original column

    def sensor_table(self) -> pd.DataFrame:
        rows = [{"channel": s.channel, "kind": s.kind, "type": s.type, "description": s.description,
                 "height_m": s.height, "bearing_deg": s.bearing, "slope": s.slope, "offset": s.offset,
                 "units": s.units, "serial": s.serial, "effective": s.effective,
                 "column": next((k for k, v in self.raw_columns.items() if v.startswith(f"Ch{s.channel}_")), None)}
                for s in self.sensors]
        return pd.DataFrame(rows)


def _kv(line: str):
    if ":" not in line:
        return None, None
    k, _, v = line.partition(":")
    return k.strip(), v.strip()


def parse_header(lines: list[str]) -> tuple[dict, list[Sensor], int]:
    site, sensors, cur, section = {}, [], None, None
    for i, line in enumerate(lines):
        s = line.rstrip("\n")
        if s.strip() == "Data":
            return site, sensors, i + 1
        if s.startswith("Timestamp"):
            return site, sensors, i
        if s.strip() in ("Site Properties", "Sensor History", "Logger History", "iPack History", "Export Parameters"):
            section = s.strip()
            continue
        k, v = _kv(s)
        if k is None:
            continue
        if section == "Site Properties":
            site[k] = v
        elif section == "Sensor History":
            if k == "Channel":
                cur = Sensor(channel=int(v), type="")
                sensors.append(cur)
            elif cur is not None:
                num = _num(v)
                if k == "Type":
                    cur.type = v
                elif k == "Description":
                    cur.description = v
                elif k == "Height":
                    cur.height = num
                elif k == "Bearing":
                    cur.bearing = num
                elif k == "Scale Factor":
                    cur.slope = num
                elif k == "Offset":
                    cur.offset = num
                elif k == "Units":
                    cur.units = v
                elif k == "Serial Number":
                    cur.serial = v
                elif k == "Effective Date":
                    cur.effective = v
                else:
                    cur.extra[k] = v
    raise ValueError("No data section found")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


COL = re.compile(r"^Ch(\d+)_(\w+?)_([\d.]+)m_(\w+?)_(\w+)_(.+)$")


def read(path_or_buffer) -> MastExport:
    if hasattr(path_or_buffer, "read"):
        text = path_or_buffer.read()
        text = text.decode("utf-8", "replace") if isinstance(text, bytes) else text
    else:
        text = Path(path_or_buffer).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines(keepends=True)
    site, sensors, start = parse_header(lines)
    df = pd.read_csv(_io.StringIO("".join(lines[start:])), sep="\t")
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.set_index("Timestamp").sort_index()
    df = df[~df.index.duplicated()]
    df.index.name = "timestamp"

    by_ch = {s.channel: s for s in sensors}
    # anemometers sharing a height get the boom direction in their name, e.g. WS_120_NNW
    heights = pd.Series([s.height for s in sensors if s.kind == "WS"])
    dup_heights = set(heights[heights.duplicated(keep=False)])

    data, stats, raw_cols = {}, {}, {}
    for c in df.columns:
        m = COL.match(c)
        if not m:
            continue
        ch, _, h, orient, stat, _unit = int(m.group(1)), m.group(2), float(m.group(3)), m.group(4), m.group(5), m.group(6)
        s = by_ch.get(ch)
        kind = s.kind if s else "X"
        if kind == "X":
            continue
        hh = f"{h:g}"
        name = f"{kind}_{hh}"
        if kind == "WS" and h in dup_heights:
            name += f"_{orient}"
        stats[f"{name}|{stat}"] = pd.to_numeric(df[c], errors="coerce")
        if stat == "Avg":
            data[name] = stats[f"{name}|Avg"]
            raw_cols[name] = c
        elif stat == "SD" and kind == "WS":
            data[name + "_SD"] = stats[f"{name}|SD"]
    data = pd.DataFrame(data)
    # standard names for the rest of the package: WS_<h>_SD must follow the WS name
    site_info = {"name": site.get("Site Description") or site.get("Project", ""),
                 "latitude": _num(site.get("Latitude")), "longitude": _num(site.get("Longitude")),
                 "elevation": _num(site.get("Elevation")), "time_zone": site.get("Time Zone", "")}
    return MastExport(site_info, sensors, data, pd.DataFrame(stats), raw_cols)
