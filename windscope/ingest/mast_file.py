"""Read a mast data file from any common logger, without assuming one layout.

Every logger export has the same skeleton: some header lines, one row of column names, then rows that start with
a date. So the reader finds the first row that starts with a date and has numbers after it, and works backwards to
the column names. Only then does it look at the header, which it understands for two layouts:

- NRG SymphoniePRO Desktop ("Sensor History", columns such as Ch1_Anem_120.00m_NNW_Avg_m/s)
- NRG Symphonie Data Retriever, the older loggers ("-----Sensor Information-----", columns such as CH1Avg)

For anything else (Windographer, Campbell, a CSV made in Excel) the sensor list is guessed from the column names.
Guesses are shown to the engineer in an editable table, and build() makes the standard columns from that table.

Steps: load() file -> LoggerTable, sensor_table() -> editable table, build() -> MastExport.
"""
from __future__ import annotations

import io as _io
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

KINDS = ["WS", "WD", "T", "P", "RH", "X"]
STATS = ["Avg", "SD", "Max", "Min"]
SENSOR_COLUMNS = ["channel", "kind", "type", "description", "height_m", "bearing_deg", "slope", "offset", "units",
                  "serial", "effective", "source"]


class MastFileError(ValueError):
    """The file could not be read. The message says what was found and what to do."""


@dataclass
class Sensor:
    channel: int
    type: str = ""
    description: str = ""
    height: float | None = None
    bearing: float | None = None
    slope: float | None = None
    offset: float | None = None
    units: str = ""
    serial: str = ""
    effective: str = ""
    kind_hint: str | None = None          # set when the kind was read from the column name
    label: str = ""                       # part of the name that tells two sensors at one height apart

    @property
    def kind(self) -> str:
        if self.kind_hint:
            return self.kind_hint
        t, d, u = self.type.lower(), self.description.lower(), self.units.lower().strip()
        if t == "anemometer":
            return "WS"
        if t == "vane":
            return "WD"
        if "vertical" in d or "no scm" in d or "not installed" in d:
            return "X"
        if "anem" in d or u in ("m/s", "mph", "kn", "knots", "km/h"):
            return "WS"
        if "vane" in d or u in ("deg", "degrees", "°"):
            return "WD"
        if "temp" in d or u in ("c", "f", "°c", "°f", "deg c", "degc", "k"):
            return "T"
        if "baro" in d or "pressure" in d or u in ("mb", "mbar", "hpa", "kpa", "mmhg", "inhg"):
            return "P"
        if "rh" in d.split() or "rh" in t.split() or "humid" in d or u in ("%", "%rh"):
            return "RH"
        return "X"


@dataclass
class LoggerTable:
    """A file as read: numbers with their original column names, plus what the header said."""
    data: pd.DataFrame                    # raw column names, time index
    site: dict
    sensors: list[Sensor]
    columns: dict                         # channel -> {stat: raw column}
    layout: str
    notes: list[str] = field(default_factory=list)

    def sensor_table(self) -> pd.DataFrame:
        rows = [{"channel": s.channel, "kind": s.kind, "type": s.type, "description": s.description, "height_m": s.height,
                 "bearing_deg": s.bearing, "slope": s.slope, "offset": s.offset, "units": s.units, "serial": s.serial,
                 "effective": s.effective, "source": self.columns.get(s.channel, {}).get("Avg")} for s in self.sensors]
        t = pd.DataFrame(rows, columns=SENSOR_COLUMNS)
        for c in ("height_m", "bearing_deg", "slope", "offset"):
            t[c] = pd.to_numeric(t[c], errors="coerce").astype(float)
        return t


@dataclass
class MastExport:
    site: dict
    sensors: pd.DataFrame                 # sensor table with the standard column name of each channel
    data: pd.DataFrame                    # standard columns: WS_<h>, WS_<h>_SD, WD_<h>, T_<h>, P_<h>, RH_<h>
    stats: pd.DataFrame                   # every statistic, named <standard name>|<stat>
    notes: list[str] = field(default_factory=list)
    layout: str = ""

    def sensor_table(self) -> pd.DataFrame:
        return self.sensors.copy()


# ---------------------------------------------------------------- bytes to rows

def _bytes(source) -> tuple[bytes, str]:
    name = str(getattr(source, "name", source if isinstance(source, (str, Path)) else "file"))
    if hasattr(source, "getvalue"):       # an upload is read again on every rerun, so do not depend on its position
        b = source.getvalue()
    elif hasattr(source, "read"):
        b = source.read()
    else:
        b = Path(source).read_bytes()
    return (b.encode() if isinstance(b, str) else b), Path(name).name


def decode(b: bytes) -> str:
    """Text from bytes. Windows logger software writes UTF-8, UTF-16 or a Windows code page."""
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return b.decode("utf-16", "replace")
    if b[:3] == b"\xef\xbb\xbf":
        return b.decode("utf-8-sig", "replace")
    head = b[:4000]
    if head.count(0) > len(head) / 5:     # UTF-16 without a marker: every other byte is zero
        return b.decode("utf-16-le" if head[1::2].count(0) > head[0::2].count(0) else "utf-16-be", "replace")
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("cp1252", "replace")


def _text(b: bytes, name: str) -> str:
    if name.lower().endswith((".rld", ".rwd")):
        raise MastFileError("This is a raw logger file, which only NRG's software can open. In SymphoniePRO Desktop or "
                            "Symphonie Data Retriever, export the measurements as text and upload that .txt file.")
    if b[:4] == b"PK\x03\x04" or b[:4] == b"\xd0\xcf\x11\xe0":
        try:
            sheets = pd.read_excel(_io.BytesIO(b), header=None, sheet_name=None)
        except Exception as e:
            raise MastFileError(f"The file looks like Excel or a zip but could not be opened ({e}). "
                                "Unzip it, or save it as .xlsx or .csv.") from e
        big = max(sheets.values(), key=len)
        return big.to_csv(sep="\t", header=False, index=False)
    text = decode(b)
    if not text.strip():
        raise MastFileError("The file is empty.")
    return text


_DATE = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?!\d)|^\d{1,2}[-/ ][A-Za-z]{3,9}[-/ ]\d{2,4}|^\d{4}\d{2}\d{2}([ T_]?\d{4,6})?$")
_TIME = re.compile(r"^\d{1,2}:\d{2}")
_TS_NAME = re.compile(r"^(date|time|timestamp|time ?stamp|datetime|date[ _/&-]*time.*|tmstamp|timestamp.*)$", re.I)


def _cells(line: str, sep: str) -> list[str]:
    return [c.strip().strip('"').strip() for c in line.rstrip("\r\n").split(sep)]


def _is_number(s: str) -> bool:
    try:
        float(s.replace(",", "."))
        return True
    except ValueError:
        return False


def _first_data_row(lines: list[str]) -> tuple[int, str]:
    """(index, separator) of the first row that starts with a date followed by numbers."""
    for i, line in enumerate(lines[:3000]):
        if not line.lstrip(' "\ufeff')[:1].isdigit():
            continue
        for sep in ("\t", ";", ",", "|"):
            c = _cells(line, sep)
            if len(c) >= 2 and _DATE.match(c[0]):
                rest = c[2:] if _TIME.match(c[1]) and not _is_number(c[1]) else c[1:]
                blank_or_number = sum(_is_number(x) or x in ("", "NaN", "nan", "NAN", "-") for x in rest)
                if rest and any(_is_number(x) for x in rest) and blank_or_number >= 0.5 * len(rest):
                    return i, sep
    first = [l.strip()[:80] for l in lines if l.strip()][:3]
    raise MastFileError("No measurement rows found: no line starts with a date followed by numbers. The file begins with: "
                        + " / ".join(first) + ". Export the measurements (10-minute averages) as text and try again.")


def _header_row(lines: list[str], start: int, sep: str) -> int | None:
    """The column-name row above the data. Units rows may sit in between, as in Campbell files."""
    above = [i for i in range(max(0, start - 6), start) if len(_cells(lines[i], sep)) >= 2]
    for i in reversed(above):
        if _TS_NAME.match(_cells(lines[i], sep)[0]):
            return i
    if above and above[-1] == start - 1:
        return above[-1]
    return None


def parse_times(s: pd.Series) -> pd.Series:
    """Dates in whatever order the file uses. 03/04/2025 is settled by which reading gives an even time step."""
    s = s.astype(str).str.strip().str.strip('"')
    if s.str.match(r"^\d{4}[-/.]").mean() > 0.5:
        t = pd.to_datetime(s, errors="coerce")
        if t.isna().mean() > 0.01:
            t = pd.to_datetime(s, errors="coerce", format="mixed")
        return t
    with warnings.catch_warnings():       # pandas warns when it has to try several date formats, which is the point here
        warnings.simplefilter("ignore")
        best, best_key = None, None
        for dayfirst in (True, False):
            t = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed" if len(s) < 1000 else None)
            if t.isna().mean() > 0.01:
                t = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed")
            d = t.dropna().diff().dropna()
            even = (d == d.mode().iloc[0]).mean() if len(d) else 0
            span = (t.max() - t.min()).days if t.notna().any() else 10 ** 6
            key = (round(-t.isna().mean(), 3), round(even, 5), -span)
            if best is None or key > best_key:
                best, best_key = t, key
    return best


def _read_rows(lines: list[str], start: int, header: int | None, sep: str) -> tuple[pd.DataFrame, list[str]]:
    notes = []
    names = _cells(lines[header], sep) if header is not None else []
    first = _cells(lines[start], sep)
    width = max(len(names), len(first))
    names += [f"column {i + 1}" for i in range(len(names), width)]
    seen: dict = {}
    for i, n in enumerate(names):         # blank and repeated names must still be separate columns
        n = n or f"column {i + 1}"
        seen[n] = seen.get(n, 0) + 1
        names[i] = n if seen[n] == 1 else f"{n} ({seen[n]})"
    body = "".join(l if l.endswith("\n") else l + "\n" for l in lines[start:])
    comma = sep != "," and any(re.match(r"^-?\d+,\d+$", x) for x in first)
    df = pd.read_csv(_io.StringIO(body), sep=sep, header=None, names=names, index_col=False, dtype={0: str, names[0]: str},
                     decimal="," if comma else ".", on_bad_lines="skip", low_memory=False, skipinitialspace=True,
                     na_values=["-", "--", "NAN", "N/A", "null", "9999", "9999.0", "-9999", "-999", "-999.0", "9998.9"])
    ts, rest = df.iloc[:, 0].astype(str), df.columns[1:]
    if width > 2 and _TIME.match(first[1]) and not _is_number(first[1]):
        ts, rest = ts + " " + df.iloc[:, 1].astype(str), df.columns[2:]
    t = parse_times(ts)
    bad = int(t.isna().sum())
    if bad:
        notes.append(f"{bad} rows without a readable date were skipped.")
    out = df[list(rest)].apply(pd.to_numeric, errors="coerce")
    out.index = pd.DatetimeIndex(t, name="timestamp")
    out = out[out.index.notna()].sort_index()
    if len(out) < 2:
        raise MastFileError("Fewer than two rows with a readable date.")
    return out.dropna(axis=1, how="all"), notes


# ---------------------------------------------------------------- headers

def _num(v):
    m = re.search(r"-?\d+(?:\.\d+)?", str(v or ""))
    return float(m.group()) if m else None


def _coord(v) -> float | None:
    """'11.2', "N 014° 06.000'" or '14 06 30 N' to decimal degrees."""
    s = str(v or "").strip().upper()
    n = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    if not n:
        return None
    x = sum(p / 60 ** i for i, p in enumerate(n[:3]))
    return -x if s.startswith("-") or re.search(r"[SW]", s) else x


def tz_text(v) -> str:
    """'5.5', '+05:30' or 'UTC+5:30' to 'UTC+5:30'. Empty when the file does not say."""
    m = re.search(r"([+-]?)\s*(\d{1,2})(?::?(\d{2})\b|(\.\d+))?", str(v or ""))
    if not m:
        return "UTC+0:00" if str(v or "").strip().upper() in ("UTC", "GMT") else ""
    minutes = int(m.group(3)) if m.group(3) else round(float(m.group(4) or 0) * 60)
    return f"UTC{m.group(1) or '+'}{int(m.group(2))}:{minutes:02d}"


_FIELDS = {"type": "type", "description": "description", "serial number": "serial", "units": "units",
           "effective date": "effective", "height": "height", "bearing": "bearing", "scale factor": "slope", "offset": "offset"}


def _parse_header(lines: list[str], sep: str) -> tuple[dict, list[Sensor], list[str]]:
    """Site and sensors from an NRG header (SymphoniePRO or Symphonie Data Retriever)."""
    site, sensors, notes, section, imperial = {}, [], [], "", False
    for line in lines:
        c = _cells(line, sep)
        key = c[0].strip("- ").rstrip(":").strip().lower()
        val = next((x for x in c[1:] if x), "")
        if not val and ":" in c[0] and not c[0].endswith(":"):       # "Key: value" without a separator
            key, _, val = (x.strip() for x in c[0].partition(":"))
            key = key.lower()
        if not val and key in ("site properties", "site information", "sensor history", "sensor information", "logger history",
                               "logger information", "ipack history", "export parameters"):
            section = key.split()[0]
            continue
        if key in ("channel", "channel #"):
            section = "sensor"
            if _num(val) is not None:
                sensors.append(Sensor(channel=int(_num(val))))
            continue
        if section == "sensor" and sensors and key in _FIELDS:
            f = _FIELDS[key]
            if f in ("height", "bearing", "slope", "offset"):
                x = _num(val)
                if f == "height" and x is not None and re.search(r"\bft\b|feet", val.lower()):
                    x = round(x * 0.3048, 2)
                setattr(sensors[-1], f, x)
            else:
                setattr(sensors[-1], f, val if val.strip("- ") else "")
        elif section == "site":
            site.setdefault(key, val)
            imperial |= key == "site units" and val.lower().startswith("imp")
    if imperial:
        for s in sensors:
            s.height = None if s.height is None else round(s.height * 0.3048, 2)
        notes.append("The header uses imperial units, so sensor heights were converted from feet to metres.")

    latest: dict[int, Sensor] = {}        # a replaced sensor is listed again; the latest entry describes the mast now
    for s in sensors:
        old = latest.get(s.channel)
        if old is not None:
            a, b = (old, s) if str(s.effective) >= str(old.effective) else (s, old)
            for what, f in (("height", "height"), ("bearing", "bearing"), ("slope", "slope"), ("offset", "offset")):
                if getattr(a, f) != getattr(b, f):
                    notes.append(f"Channel {s.channel}: {what} changed from {getattr(a, f)} to {getattr(b, f)} on {b.effective}. "
                                 "The latest value is used.")
            s = b
        latest[s.channel] = s
    return site, [latest[k] for k in sorted(latest)], notes


# ---------------------------------------------------------------- column names

_PRO = re.compile(r"^Ch(\d+)_", re.I)
_SDR = re.compile(r"^CH(\d+)(Avg|SD|Max|Min)$", re.I)
_STD = re.compile(r"^(WS|WD|T|P|RH)_(\d+(?:\.\d+)?)(?:_([A-Za-z0-9]+?))??(_SD)?$")
_STAT_WORDS = [("SD", r"sd|std|stdev|stddev|std\.? ?dev|dev|sigma|standard deviation"), ("Max", r"max|maximum|gust|gst"),
               ("Min", r"min|minimum"), ("Avg", r"avg|average|mean|ave")]
_KIND_WORDS = [("X", r"vertical|inclin\w*|battery|batt|volt\w*|ti|turbulence|record|rn|diff\w*|status|quality|availability|cnr"),
               ("WD", r"wd|dir\w*|vane\w*|winddir\w*"),
               ("RH", r"rh|hum\w*|relhum\w*"), ("T", r"t|temp\w*|airtemp\w*"),
               ("P", r"p|pres\w*|baro\w*|bp|airpress\w*"),
               ("WS", r"ws|speed|spd|anem\w*|vel\w*|windspeed\w*|v|a|wind")]


def _tokens(name: str) -> str:
    """'WS_120m_NNW_Avg' and 'WindSpeed120mStd' to space separated lower case words."""
    s = re.sub(r"\[.*?\]|\(.*?\)", " ", name)
    s = re.sub(r"(?<![A-Za-z])(?:m/s|mps|deg|degc|hpa|mbar|mb|km/h|mph)(?![A-Za-z])", " ", s, flags=re.I)
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", s)                  # the boom letter in 'Spd80mNStd'
    s = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", s)
    return re.sub(r"[^a-z0-9.]+", " ", s.lower()).strip()


def _find(words, text):
    return next((k for k, p in words if re.search(rf"(?<![a-z])(?:{p})(?![a-z])", text)), None)


def guess_column(name: str) -> dict:
    """What a column holds, from its name: kind, height, statistic, and a label for a second sensor at that height."""
    m = _STD.match(name)
    if m:
        return {"kind": m.group(1), "height": float(m.group(2)), "stat": "SD" if m.group(4) else "Avg",
                "label": (m.group(3) or "").upper()}
    t = _tokens(name)
    stat = _find(_STAT_WORDS, t) or "Avg"
    kind = _find(_KIND_WORDS, t) or "X"
    h = re.search(r"(?<![\d.])(\d{1,3}(?:\.\d+)?) m(?![a-z])", t)
    if not h:                             # no unit: a number that could be a sensor height, not a channel number
        nums = [x for x in re.findall(r"(?<![\d.])\d{1,3}(?:\.\d+)?(?![\d.])", t)]
        h_val = next((float(x) for x in nums if 10 <= float(x) <= 300), None)
        if h_val is None and kind in ("T", "P", "RH") and nums:
            h_val = float(nums[0])
    else:
        h_val = float(h.group(1))
    side = re.search(r"(?<![a-z])(nne|ene|ese|sse|ssw|wsw|wnw|nnw|ne|se|sw|nw|n|e|s|w|a|b)$",
                     re.sub(rf" (?:{'|'.join(p for _, p in _STAT_WORDS)})\b", "", t))
    label = side.group(1).upper() if side else ""
    return {"kind": kind, "height": h_val, "stat": stat, "label": label}


COMPASS = {k: i * 22.5 for i, k in enumerate("N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split())}


def _drop_averages(data: pd.DataFrame, sensors: list[Sensor], columns: dict) -> list[str]:
    """Windographer can add the average of two booms as an extra column. It is not a sensor, and it would vouch for a faulty one."""
    notes = []
    speed = [s for s in sensors if s.kind == "WS" and s.height is not None and "Avg" in columns.get(s.channel, {})]
    for s in speed:
        same = [data[columns[o.channel]["Avg"]] for o in speed if o is not s and o.height == s.height and o.kind == "WS"]
        if len(same) < 2:
            continue
        own, parts = data[columns[s.channel]["Avg"]], pd.concat(same, axis=1)
        both = parts.notna().all(axis=1) & own.notna()
        if both.sum() > 100 and ((own - parts.mean(axis=1)).abs()[both] < 0.011).mean() > 0.98:
            s.kind_hint = "X"
            notes.append(f"{columns[s.channel]['Avg']} is the average of the other speeds at {s.height:g} m, so it is not used as a sensor.")
    return notes


def _drop_unused(data: pd.DataFrame, sensors: list[Sensor], columns: dict) -> list[str]:
    """A logger input with nothing connected: no height was entered and it never measured anything."""
    notes = []
    for s in sensors:
        c = columns.get(s.channel, {}).get("Avg")
        if s.kind != "WS" or s.height or c is None or c not in data:
            continue
        v = data[c].dropna()
        if len(v) and (v == v.mode().iloc[0]).mean() > 0.99:
            s.kind_hint = "X"
            notes.append(f"{c} has no height and never measured anything, so it is treated as an unused input.")
    return notes


def _nrg_columns(cols, sensors: list[Sensor]) -> dict:
    """channel -> {stat: column} for Ch1_Anem_120.00m_NNW_Avg_m/s and CH1Avg names. Fills gaps in the sensor list."""
    by_ch = {s.channel: s for s in sensors}
    out: dict = {}
    for c in cols:
        m = _SDR.match(c)
        if m:
            ch, stat = int(m.group(1)), next(s for s in STATS if s.lower() == m.group(2).lower())
        else:
            m = _PRO.match(c)
            if not m:
                continue
            ch = int(m.group(1))
            s = re.search(r"_(Avg|SD|Max|Min)(?:_|$)", c, re.I)
            if not s:                     # gust direction, sample counts and similar
                continue
            stat = next(x for x in STATS if x.lower() == s.group(1).lower())
        if ch not in by_ch:
            g = guess_column(c)
            unit = c.rsplit("_", 1)[-1] if _PRO.match(c) else ""
            low = c.lower()
            typ = "Anemometer" if "anem" in low else "Vane" if "vane" in low else ""
            by_ch[ch] = Sensor(ch, type=typ, height=g["height"], units=unit)
            sensors.append(by_ch[ch])
        s = by_ch[ch]
        name_h = re.search(r"_([\d.]+)m_", c)
        if s.height is None and name_h:
            s.height = float(name_h.group(1))
        o = re.search(r"m_([NESW]{1,3})_", c)
        if o:
            s.label = o.group(1)
        out.setdefault(ch, {}).setdefault(stat, c)
    sensors.sort(key=lambda s: s.channel)
    return out


def _generic_columns(cols) -> tuple[list[Sensor], dict]:
    sensors, columns, index = [], {}, {}
    for c in cols:
        g = guess_column(c)
        key = (g["kind"], g["height"], g["label"]) if g["kind"] != "X" and g["height"] is not None else ("?", _strip_stat(c), "")
        ch = index.get(key)
        if ch is not None and g["stat"] in columns[ch]:              # same description twice: a second sensor
            key, ch = (*key, c), None
        if ch is None:
            ch = index[key] = len(sensors) + 1
            unit = re.search(r"[\[(]\s*([^\])]+?)\s*[\])]", c)
            sensors.append(Sensor(ch, description=c, height=g["height"], kind_hint=g["kind"], label=g["label"],
                                  bearing=COMPASS.get(g["label"]) if g["kind"] == "WS" else None,
                                  units=unit.group(1) if unit else ""))
            columns[ch] = {}
        columns[ch][g["stat"]] = c
    for ch, st in columns.items():
        if "Avg" not in st:               # only a maximum or a deviation: nothing to use as a mean
            sensors[ch - 1].kind_hint = "X"
    return sensors, columns


def _strip_stat(c: str) -> str:
    return re.sub(rf"(?<![a-z])(?:{'|'.join(p for _, p in _STAT_WORDS)})(?![a-z])", "", _tokens(c)).strip()


# ---------------------------------------------------------------- public functions

def load(source) -> LoggerTable:
    """Read one file, or a list of files from the same mast (monthly exports), into one table."""
    if isinstance(source, (list, tuple)):
        if not source:
            raise MastFileError("No file given.")
        parts = [load(s) for s in source]
        return parts[0] if len(parts) == 1 else _join(parts)
    b, name = _bytes(source)
    lines = _text(b, name).splitlines(keepends=True)
    lines[0] = lines[0].lstrip("\ufeff")
    start, sep = _first_data_row(lines)
    header = _header_row(lines, start, sep)
    data, notes = _read_rows(lines, start, header, sep)
    if header is None:
        notes.append("The file has no row of column names. Set what each column is in the Sensors table.")
    top = lines[:header if header is not None else start]
    site, sensors, hn = _parse_header(top, sep)
    if not sensors and any("\t" in l for l in top) and sep != "\t":
        site, sensors, hn = _parse_header(top, "\t")
    notes += hn
    columns = _nrg_columns(data.columns, sensors)
    if columns:
        layout = "NRG Symphonie Data Retriever" if any(_SDR.match(c) for c in data.columns) else "NRG SymphoniePRO"
        sensors = [s for s in sensors if s.channel in columns]
    else:
        layout = "column names"
        sensors, columns = _generic_columns(data.columns)
        notes += _drop_averages(data, sensors, columns)
    notes += _drop_unused(data, sensors, columns)
    pick = lambda *k: next((site[x] for x in k if site.get(x)), "")
    info = {"name": pick("site description", "site desc", "project", "site location") or Path(name).stem,
            "latitude": _coord(pick("latitude")), "longitude": _coord(pick("longitude")),
            "elevation": _num(pick("elevation", "site elevation")), "time_zone": tz_text(pick("time zone", "time offset (hrs)", "time offset"))}
    return _finish(LoggerTable(data, info, sensors, columns, layout, notes))


def read_columns(source) -> pd.DataFrame:
    """Any dated table with its own column names, as in a cleaned file that WindPRO wrote."""
    b, name = _bytes(source)
    lines = _text(b, name).splitlines(keepends=True)
    start, sep = _first_data_row(lines)
    df, _ = _read_rows(lines, start, _header_row(lines, start, sep), sep)
    return df[~df.index.duplicated()]


def _finish(t: LoggerTable) -> LoggerTable:
    dup = int(t.data.index.duplicated().sum())
    if dup:
        t.notes.append(f"{dup} repeated timestamps were dropped, keeping the first record.")
        t.data = t.data[~t.data.index.duplicated()]
    gap = t.data.index.to_series().diff().max()
    if gap > pd.Timedelta("180D"):        # a logger that lost its clock restarts years back
        end = t.data.index[t.data.index.to_series().diff().argmax()]
        t.notes.append(f"There is a gap of {gap.days} days before {end}. If the logger clock was reset, correct the dates first.")
    return t


def _join(parts: list[LoggerTable]) -> LoggerTable:
    parts = sorted(parts, key=lambda p: p.data.index[0])
    last = parts[-1]                      # the newest header describes the mast now
    sensors = {s.channel: s for p in parts for s in p.sensors}
    columns: dict = {}
    if len({p.layout for p in parts}) > 1:
        raise MastFileError("These files come from different loggers or layouts. Upload files from one mast and one export type.")
    if last.layout == "column names" and any(list(p.data.columns) != list(last.data.columns) for p in parts):
        raise MastFileError("These files do not have the same columns, so they cannot be joined.")
    frames, notes = [], []
    for p in parts:
        ren = {}
        for ch, st in p.columns.items():  # a renamed column (height corrected in the logger) still belongs to its channel
            for stat, c in st.items():
                ren[c] = columns.setdefault(ch, {}).setdefault(stat, c)
        frames.append(p.data.rename(columns=ren))
        notes += [n for n in p.notes if n not in notes]
        for s in p.sensors:
            if sensors[s.channel].height != s.height:
                notes.append(f"Channel {s.channel} is at {s.height} m in one file and {sensors[s.channel].height} m in another. "
                             "The newest is used.")
    data = pd.concat(frames).sort_index(kind="stable")
    notes.insert(0, f"{len(parts)} files joined.")
    return _finish(LoggerTable(data, last.site, [sensors[k] for k in sorted(sensors)], columns, last.layout, notes))


def _to_si(kind: str, units: str, v: pd.Series, spread: bool) -> pd.Series:
    """Speed to m/s, temperature to deg C, pressure to hPa. A standard deviation is scaled but not shifted."""
    u = units.lower().replace("°", "").replace("deg ", "").replace("deg", "").strip()
    if kind == "WS":
        return v * {"mph": 0.44704, "km/h": 1 / 3.6, "kph": 1 / 3.6, "kn": 0.514444, "knots": 0.514444, "kts": 0.514444}.get(u, 1.0)
    if kind == "T" and u == "f":
        return v * 5 / 9 if spread else (v - 32) * 5 / 9
    if kind == "T" and u == "k":
        return v if spread else v - 273.15
    if kind == "P":
        return v * {"kpa": 10.0, "pa": 0.01, "mmhg": 1.333224, "inhg": 33.86389}.get(u, 1.0)
    return v


def build(table: LoggerTable, sensors: pd.DataFrame | None = None, site: dict | None = None) -> MastExport:
    """Standard columns from a table and its sensor list. Pass an edited sensor list to correct a kind or a height."""
    t = (table.sensor_table() if sensors is None else sensors).copy()
    labels = {s.channel: s.label for s in table.sensors}
    ok = t["kind"].isin(KINDS[:-1]) & t["height_m"].notna() & t["source"].notna()
    shared = t[ok].groupby(["kind", "height_m"])["channel"].transform("size") > 1
    names, used = {}, set()
    for i, r in t[ok].iterrows():
        name = f"{r['kind']}_{r['height_m']:g}"
        if r["kind"] == "WS" and shared[i]:
            lab = labels.get(r["channel"], "")
            name = f"{name}_{lab}" if lab and f"{name}_{lab}" not in used else f"{name}_Ch{r['channel']}"
        elif name in used:
            name = f"{name}_Ch{r['channel']}"        # a second vane or thermometer at one height is kept, not overwritten
        used.add(name)
        names[i] = name
    t["column"] = pd.Series(names, dtype=object).reindex(t.index)

    data, stats = {}, {}
    for i, name in names.items():
        r = t.loc[i]
        unit = str(r["units"] or "") if pd.notna(r["units"]) else ""
        for stat, c in table.columns[r["channel"]].items():
            v = _to_si(r["kind"], unit, table.data[c], stat == "SD")
            stats[f"{name}|{stat}"] = v
            if stat == "Avg":
                data[name] = v
            elif stat == "SD" and r["kind"] == "WS":
                data[name + "_SD"] = v
        if pd.notna(r["offset"]):         # the value a dead sensor reads, in the same unit as the data
            t.loc[i, "offset"] = float(_to_si(r["kind"], unit, pd.Series([float(r["offset"])]), False).iloc[0])
    info = {**table.site, **(site or {})}
    frame = pd.DataFrame(data, index=table.data.index)
    return MastExport(info, t, frame, pd.DataFrame(stats, index=table.data.index), list(table.notes), table.layout)


def missing(export: MastExport) -> list[str]:
    """What still has to be set by hand before the workflow can run."""
    out = []
    if not any(c.startswith("WS_") for c in export.data):
        out.append("No wind speed column with a height was recognised. In the Sensors table set kind to WS and fill height_m "
                   "for each anemometer.")
    t = export.sensors
    lost = t[t["kind"].isin(KINDS[:-1]) & t["height_m"].isna()]
    if len(lost) and not out:
        out.append(f"No height for {', '.join(str(x) for x in lost['source'])}. Fill height_m in the Sensors table to use them.")
    return out


def read(source) -> MastExport:
    """load() and build() in one call, for files whose header or names are complete."""
    return build(load(source))
