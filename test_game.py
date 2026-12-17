import json

import numpy as np
import pytest

from game_rules import LEVELS, PLAYER_VARS, evaluate, playback_series, level_params
from scene3d import build_html, diagram_series
from system_model import simulate


def test_every_level_starts_failing():
    """The starting plan should not already win: the player has to adjust it."""
    for level, lv in LEVELS.items():
        res, _ = evaluate(level, lv["start"], dt=2.0)
        assert not res["success"], level


@pytest.mark.parametrize("level,plan", [
    ("1. Training day", dict(T_evap=0.0, mdot=0.03, m_pcm=1.5, t_pad=3600.0)),
    ("2. Humid afternoon", dict(T_evap=10.0, mdot=0.01, m_pcm=1.5, t_pad=3600.0)),
    ("3. Heavy payload", dict(T_evap=0.0, mdot=0.03, m_pcm=1.5, t_pad=3600.0)),
    ("4. Long hold", dict(T_evap=5.0, mdot=0.01, m_pcm=3.0, t_pad=3600.0)),
])
def test_every_level_is_winnable(level, plan):
    res, _ = evaluate(level, {**LEVELS[level]["start"], **plan})
    assert res["success"], (level, res["message"])
    assert 0 <= res["score"] <= 100 and res["stars"] in (1, 2, 3)


def test_too_little_cooling_overheats():
    res, _ = evaluate("1. Training day", {**LEVELS["1. Training day"]["start"], "m_pcm": 0.0, "T_evap": 25.0})
    assert res["code"] == "overheat"
    assert res["t_fail"] >= res["t_lift"]


def test_too_much_prechill_fails_cold():
    """Each 'too cold' failure mode is reachable."""
    lv = "1. Training day"
    assert evaluate(lv, {**LEVELS[lv]["start"], "T_evap": -10.0, "mdot": 0.005})[0]["code"] == "freeze"
    lv = "2. Humid afternoon"
    assert evaluate(lv, LEVELS[lv]["start"])[0]["code"] == "condensation"
    lv = "4. Long hold"
    res, _ = evaluate(lv, {**LEVELS[lv]["start"], "T_evap": 0.0, "mdot": 0.03, "t_pad": 7200.0, "m_pcm": 0.0})
    assert res["code"] == "cold_soak"


def test_failure_is_first_violation_in_time():
    lv = "2. Humid afternoon"
    res, r = evaluate(lv, LEVELS[lv]["start"])
    p = level_params(lv, LEVELS[lv]["start"])
    t = r["t"]
    before = t < res["t_fail"]
    assert np.all(r["Te"][before] <= p["T_lim"])
    assert np.all(r["Te"][before] >= p["T_min"])


def test_player_ranges_contain_start_values():
    for lv in LEVELS.values():
        for k, (_, lo, hi, _, scale, _) in PLAYER_VARS.items():
            assert lo <= lv["start"][k] / scale <= hi, k


def test_scene_html_is_valid_json_payload():
    lv = "1. Training day"
    res, r = evaluate(lv, LEVELS[lv]["start"])
    p = level_params(lv, LEVELS[lv]["start"])
    data = dict(mode="run", level=dict(name=lv, blurb="", T_lim=50, T_min=5, dew=6),
                p=dict(t_pad=p["t_pad"], t_gap=p["t_gap"], t_ascent=p["t_ascent"]),
                result=res, series=playback_series(r, p))
    html = build_html("game_scene.html", data)
    blob = html.split("window.DATA = ")[1].split(";</script>")[0]
    assert json.loads(blob.replace("<\\/", "</"))["result"]["code"] == res["code"]
    ser = diagram_series(simulate({"m_pcm": 0.0}))
    html2 = build_html("diagram_scene.html", dict(series=ser, start_index=0, p={}))
    assert "__DATA__" not in html2 and "NaN" not in html2
