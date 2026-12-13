import numpy as np
from system_model import DEFAULTS, simulate


def test_energy_closes():
    assert simulate({})["summary"]["err_pct"] < 1e-6


def test_step_independence():
    a = simulate({}, dt=1.0)["summary"]["Te_peak"]
    b = simulate({}, dt=0.5)["summary"]["Te_peak"]
    assert abs(a - b) < 1e-3


def test_second_law():
    r = simulate({})
    assert r["S_gen"][-1] >= 0
    assert np.all(np.diff(r["S_gen"]) >= -1e-9)


def test_pcm_lowers_peak():
    with_pcm = simulate({})["summary"]["Te_peak"]
    no_pcm = simulate({"m_pcm": 0.0})["summary"]["Te_peak"]
    assert with_pcm < no_pcm


def test_chiller_capacity_respected():
    r = simulate({"Q_ch_max": 250.0})
    assert r["Q_ch"].max() <= 250.0 + 1e-9


def test_no_cooling_after_cutoff():
    r = simulate({})
    assert np.all(r["Q_cp"][r["t"] > DEFAULTS["t_pad"]] == 0)
