import numpy as np
from transient import simulate, analytic_pad
from sssf import required_flow, conductance

P = dict(P=300, mdot=0.010, T_in=18.0, UA=30, C=15000, t_gap=300,
         t_ascent=600, T_lim=50, cp=4180.0, T0=25.0, t_pad=3600.0,
         UA_leak=0.3, T_wall=20.0)

def test_energy_closes():
    assert simulate(P)["err_pct"] < 1e-3

def test_matches_analytic():
    r = simulate(P)
    m = r["t"] <= P["t_pad"]
    assert np.max(np.abs(r["T"][m] - analytic_pad(r["t"][m], P))) < 1e-4

def test_step_independence():
    a = simulate(P, max_step=1.0)["T_peak"]
    b = simulate(P, max_step=0.5)["T_peak"]
    assert abs(a - b) < 1e-4

def test_required_flow_hits_target():
    m = required_flow(300, 30.0, 18.0, 4180.0, 30)
    assert abs(18.0 + 300 / conductance(30, m, 4180.0) - 30.0) < 1e-6