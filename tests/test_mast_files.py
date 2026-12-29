"""The mast reader against the file layouts people really upload. Every file is made from the synthetic sample mast."""
import io

import numpy as np
import pandas as pd
import pytest

from windscope import io as wio, pipeline, powercurve
from windscope.ai import anomaly
from windscope.eya import park, qa
from windscope.ingest import mast_file as mf, merge, reference

SAMPLE = "data/sample_symphonie_export.txt"


def up(name, content, enc="utf-8"):
    b = io.BytesIO(content if isinstance(content, bytes) else content.encode(enc))
    b.name = name
    return b


@pytest.fixture(scope="module")
def text(root):
    lines = (root / SAMPLE).read_text().splitlines(keepends=True)
    i = next(k for k, l in enumerate(lines) if l.startswith("Timestamp"))
    return "".join(lines[:i + 1]), lines[i + 1:i + 1 + 3000]


@pytest.fixture(scope="module")
def base(text):
    return mf.read(up("a.txt", text[0] + "".join(text[1])))


def table(text):
    head = text[0].splitlines()[-1]
    df = pd.read_csv(io.StringIO(head + "\n" + "".join(text[1])), sep="\t")
    return df, pd.to_datetime(df["Timestamp"])


def sdr(text, dates="%m/%d/%Y %I:%M:%S %p"):
    """The older Symphonie Data Retriever layout, which has other section names and no boom bearings."""
    t = mf.load(up("a.txt", text[0] + "".join(text[1])))
    df, ts = table(text)
    out = pd.DataFrame({"Date & Time Stamp": ts.dt.strftime(dates)})
    head = ["SDR\t7.05.21", "Logger Information", "Model #\t4941", "", "-----Site Information-----", "Site #\t0001",
            "Site Desc\tDemo", "Site Elevation\t650", "Latitude\tN 011° 12.000'", "Longitude\tE 077° 54.000'",
            "Time offset (hrs)\t5.5", "", "-----Sensor Information-----", ""]
    desc = {"WS": ("NRG #40C Anem, m/s", "m/s"), "WD": ("#200P Wind Vane", "deg"), "T": ("#110S Temp", "C"), "P": ("#BP20 Barom.", "mb")}
    for s in t.sensors:
        d, u = desc[s.kind]
        head += [f"Channel #\t{s.channel}", "Type\t1", f"Description\t{d}", "Details\t", "Serial Number\tSN:",
                 f"Height\t{s.height:g}   m", f"Scale Factor\t{s.slope}", f"Offset\t{s.offset}", f"Units\t{u}", ""]
        for stat, c in t.columns[s.channel].items():
            out[f"CH{s.channel}{stat}"] = df[c]
    head += ["Channel #\t20", "Type\t0", "Description\tNo SCM Installed", "Height\t", "Scale Factor\t0", "Offset\t0", "Units\t", ""]
    return "\r\n".join(head) + "\r\n" + out.to_csv(sep="\t", index=False, lineterminator="\r\n")


def named(text, date="%d-%m-%Y %H:%M"):
    df, ts = table(text)
    out = pd.DataFrame({"Date/Time": ts.dt.strftime(date)})
    for c in df.columns[1:]:
        p = c.split("_")
        if p[4] not in ("Avg", "SD"):
            continue
        kind = {"Anem": "Speed", "Vane": "Direction"}.get(p[1], "Temperature" if p[-1] == "C" else "Pressure")
        out[f"{kind} {float(p[2][:-1]):g}m {p[3]}{' SD' if p[4] == 'SD' else ''} [{'m/s' if kind == 'Speed' else p[-1]}]"] = df[c]
    return out


def same(m, base, cols=("WS_100", "WS_80", "WD_118", "T_115")):
    assert m.data.index.equals(base.data.index)
    for c in cols:
        assert np.allclose(m.data[c], base.data[c], equal_nan=True), c


def test_older_nrg_format(text, base):
    m = mf.read(up("old.txt", sdr(text), "cp1252"))
    same(m, base)
    assert m.site["latitude"] == pytest.approx(11.2) and m.site["longitude"] == pytest.approx(77.9)
    assert m.site["time_zone"] == "UTC+5:30" and m.site["elevation"] == 650
    assert {"WS_120_Ch1", "WS_120_Ch2"} <= set(m.data) and 20 not in set(m.sensors["channel"])
    clean, _ = pipeline.mast_frame(m)
    assert "WS_120" in clean and "WS_120_Ch1" not in clean


@pytest.mark.parametrize("enc", ["utf-16", "utf-16-le", "utf-8-sig"])
def test_windows_encodings(text, base, enc):
    same(mf.read(up("a.txt", text[0] + "".join(text[1]), enc)), base)


@pytest.mark.parametrize("date", ["%d-%m-%Y %H:%M", "%m/%d/%Y %H:%M", "%Y/%m/%d %H:%M:%S", "%d-%b-%Y %H:%M"])
def test_plain_csv_and_date_orders(text, base, date):
    m = mf.read(up("w.csv", named(text, date).to_csv(index=False)))
    same(m, base)
    assert {"WS_120_NNW", "WS_120_SSE", "WS_100_SD"} <= set(m.data)


def test_excel_with_title_rows(text, base):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        pd.DataFrame({"note": ["see next sheet"]}).to_excel(xw, sheet_name="Notes")
        named(text).to_excel(xw, sheet_name="Data", index=False, startrow=3)
    same(mf.read(up("w.xlsx", buf.getvalue())), base)


def test_nrg_export_saved_as_csv_by_excel(text, base):
    same(mf.read(up("a.csv", (text[0] + "".join(text[1])).replace("\t", ","))), base)


def test_units_row_below_names():
    rows = "\n".join(f'"2025-01-01 0{i // 6}:{i % 6}0:00",{i},{5 + i / 10},{200 + i}' for i in range(20))
    m = mf.read(up("c.dat", '"TOA5","mast"\n"TIMESTAMP","RECORD","WS_100m_Avg","WindDir_98m"\n"TS","RN","m/s","deg"\n"","","Avg","Smp"\n' + rows))
    assert list(m.data) == ["WS_100", "WD_98"] and m.data["WS_100"].iloc[0] == 5.0


def test_monthly_files_are_joined_in_date_order(text, base):
    a, b = up("1.txt", text[0] + "".join(text[1][:1500])), up("2.txt", text[0] + "".join(text[1][1400:]))
    m = mf.read([b, a])
    same(m, base)
    assert any("repeated timestamps" in n for n in m.notes)


def test_replaced_sensor_is_one_channel(text):
    # NRG lists a channel again when its sensor is replaced; it must not be paired with itself as a redundant boom
    block = text[0][text[0].index("Channel:\t3"):text[0].index("Channel:\t4")]
    new = block.replace("2024-10-01", "2025-01-01").replace("0.35", "0.41")
    m = mf.read(up("a.txt", text[0].replace(block, block + new) + "".join(text[1])))
    assert (m.sensors["channel"] == 3).sum() == 1 and "WS_100" in m.data
    assert m.sensors.set_index("channel").loc[3, "offset"] == 0.41
    assert any(n.startswith("Channel 3: offset changed") for n in m.notes)


def test_no_column_names_then_sensor_table_filled_by_hand(text):
    csv = named(text).iloc[:, :4].to_csv(index=False, header=False)
    t = mf.load(up("n.csv", csv))
    assert mf.missing(mf.build(t))
    s = t.sensor_table()
    s.loc[0, ["kind", "height_m"]] = ["WS", 120.0]
    m = mf.build(t, s)
    assert list(m.data) == ["WS_120"] and not mf.missing(m)


def test_corrected_height_renames_the_column(text):
    t = mf.load(up("a.txt", text[0] + "".join(text[1])))
    s = t.sensor_table()
    s.loc[s["channel"] == 3, "height_m"] = 90.0
    assert "WS_90" in mf.build(t, s).data and "WS_100" not in mf.build(t, s).data


def test_units_are_converted():
    rows = "\n".join(f"2025-01-01 00:{i}0,10,68,101.3" for i in range(6))
    m = mf.read(up("u.csv", "time,Speed 80m [mph],Temperature 78m [F],Pressure 5m [kPa]\n" + rows))
    assert m.data.iloc[0].tolist() == pytest.approx([4.4704, 20.0, 1013.0])


@pytest.mark.parametrize("name,content,says", [("a.rld", b"\x01\x02", "raw logger file"), ("a.txt", b"", "empty"),
                                               ("a.txt", b"hello\nworld\n", "begins with: hello")])
def test_unreadable_files_say_why(name, content, says):
    with pytest.raises(mf.MastFileError, match=says):
        mf.read(up(name, content))


def test_clock_adjustment_does_not_lose_the_rest_of_the_record():
    a = pd.date_range("2025-01-01", periods=100, freq="10min")
    df = pd.DataFrame({"WS_100": 5.0}, index=a.append(pd.date_range(a[-1] + pd.Timedelta("11min"), periods=100, freq="10min")))
    assert wio.regularise(df)["WS_100"].notna().sum() == 200


def test_booms_without_a_vane_are_averaged():
    i = pd.date_range("2025-01-01", periods=2, freq="10min")
    s = pd.DataFrame({"kind": "WS", "column": ["WS_120_A", "WS_120_B"], "height_m": 120.0, "bearing_deg": np.nan})
    out, _ = merge.merge_redundant(pd.DataFrame({"WS_120_A": [5.0, np.nan], "WS_120_B": [7.0, 7.0]}, index=i), s)
    assert out["WS_120"].tolist() == [6.0, 7.0]


@pytest.mark.parametrize("tz,hours", [("UTC+5:30", 5.5), ("5.5", 5.5), ("(UTC+05:30) Chennai, Kolkata", 5.5), ("UTC-3", -3), ("", 0), ("UTC", 0)])
def test_time_zone_spellings(tz, hours):
    t = pd.DatetimeIndex(["2025-01-01 12:00"])
    assert (t - reference.to_utc(t, tz))[0] == pd.Timedelta(hours=hours)


def test_open_meteo_download_is_a_valid_reference():
    rows = "\n".join(f"2025-01-01T{h:02d}:00,18.0,250" for h in range(24))
    m = mf.read(up("e.csv", "latitude,longitude\n11.0,78.5\n\ntime,wind_speed_100m (km/h),wind_direction_100m (°)\n" + rows))
    assert m.data["WS_100"].iloc[0] == pytest.approx(5.0) and "WD_100" in m.data


# ------------------------------------------------------------------------------------------------ the other inputs

def _curve(root):
    return powercurve.load_curve(root / "data" / "power_curves" / "Generic_3.3MW_D140.csv", rotor_diameter=140)


def test_short_record_runs_and_warns(root):
    raw = wio.load_csv(root / "data" / "sample_mast.csv").iloc[:15000]
    ref = wio.load_csv(root / "data" / "sample_reference.csv")
    cfg = pipeline.AssessmentConfig(curve=_curve(root), hub_height=140)
    alone = pipeline.run(raw, cfg)["summary"]
    assert alone["net_aep_mwh"] > 0 and "seasonally biased" in alone["season_note"] and alone["mean_ws_top_momm"] is None
    assert pipeline.run(raw, cfg, ref)["summary"]["lt_factor"] is not None
    with pytest.raises(ValueError, match="overlaps the mast record"):
        pipeline.run(raw, cfg, ref.iloc[:500])


def test_reference_on_the_half_hour(root):
    raw = wio.load_csv(root / "data" / "sample_mast.csv")
    ref = wio.load_csv(root / "data" / "sample_reference.csv")
    cfg = pipeline.AssessmentConfig(curve=_curve(root), hub_height=140)
    moved = pipeline.run(raw.set_axis(raw.index + pd.Timedelta("5h30min")), cfg, ref.set_axis(ref.index + pd.Timedelta("5h30min")))
    assert moved["summary"]["lt_r2"] == pytest.approx(pipeline.run(raw, cfg, ref)["summary"]["lt_r2"], abs=0.01)


@pytest.mark.parametrize("scale,unit", [(1, "kW"), (0.001, "MW"), (1000, "W")])
def test_power_curve_units_and_title_row(scale, unit):
    csv = f"My turbine,,\nSpeed [m/s],Power [{unit}],Ct\n" + "\n".join(f"{v},{p * scale},0.8" for v, p in [(3, 50), (8, 1500), (12, 3300), (25, 3300)])
    t = powercurve.curve_table(up("pc.csv", csv))
    assert t["power_kw"].max() == pytest.approx(3300) and "ct" in t


def test_park_results_on_a_later_sheet_without_coordinates():
    d = pd.DataFrame({"Label": [f"T{i}" for i in range(10)], "Gross AEP [MWh]": ["21,543.2"] * 10, "Wake loss [%]": 5.0})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        pd.DataFrame({"a": [1]}).to_excel(xw, sheet_name="Cover")
        d.to_excel(xw, sheet_name="Results", index=False, startrow=4)
    r = park.read(up("r.xlsx", buf.getvalue()))
    assert len(r) == 10 and r["gross_mwh"].iloc[0] == pytest.approx(21543.2)
    assert not park.has_coordinates(r) and len(qa.check_layout(r, rotor_d=170, rated_mw=5.0))


def test_scada_with_other_column_names(root):
    d = pd.read_csv(root / "data" / "sample_scada.csv").iloc[:3000]
    csv = pd.DataFrame({"Time": d.iloc[:, 0], "Avg Wind Speed (m/s)": d["wind_speed"], "Active Power [MW]": d["power_kw"] / 1000})
    got = anomaly.read_scada(up("s.csv", csv.to_csv(index=False)))
    assert np.allclose(got["power_kw"], d["power_kw"], equal_nan=True)
    with pytest.raises(ValueError, match="No column found for power_kw"):
        anomaly.read_scada(up("s.csv", csv.iloc[:, :2].to_csv(index=False)))
