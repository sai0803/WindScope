from windscope.ai import guardrail as g


def test_rounding_at_written_precision():
    vals = [95964.8, 33.174, 1.115]
    assert g.check("Net AEP is 95,965 MWh, CF 33.2 %, density 1.115 kg/m3.", vals) == []
    assert g.check("CF is 33 %.", vals) == []


def test_flags_invented_or_computed_numbers():
    vals = [95964.8, 33.174]
    assert g.check("Net AEP is 97,500 MWh and CF 34.1 %.", vals) == ["97,500", "34.1"]


def test_round_thousands():
    assert g.check("about 96,000 MWh", [95964.8]) == []
    assert g.check("about 90,000 MWh", [95964.8]) == ["90,000"]


def test_p_levels_and_standard_numbers_allowed():
    assert g.check("P90 per IEC 61400-15", []) == []


def test_collect_values_nested():
    assert sorted(g.collect_values({"a": 1.5, "b": [2, {"c": "3.25 m/s"}], "d": True})) == [1.5, 2.0, 3.25]
