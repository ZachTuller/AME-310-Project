import numpy as np
from scipy.integrate import solve_ivp
from sssf import cold_plate, conductance

def _rhs(t, y, p, cooling_on):
    T = y[0]
    if cooling_on:
        Q, _, _ = cold_plate(T, p["T_in"], p["mdot"], p["cp"], p["UA"])
    else:
        Q = p["UA_leak"] * (T - p["T_wall"])
    return [(p["P"] - Q) / p["C"], Q]      # dT/dt, dE_out/dt

def simulate(p, max_step=1.0):
    """Pad (cooling on) then gap + ascent (cooling off)."""
    t_cut = p["t_pad"]
    t_lift = t_cut + p["t_gap"]
    t_end = t_lift + p["t_ascent"]
    opts = dict(max_step=max_step, rtol=1e-9, atol=1e-9)
    s1 = solve_ivp(_rhs, (0, t_cut), [p["T0"], 0.0], args=(p, True), **opts)
    s2 = solve_ivp(_rhs, (t_cut, t_end), s1.y[:, -1], args=(p, False), **opts)
    t = np.concatenate([s1.t, s2.t[1:]])
    T = np.concatenate([s1.y[0], s2.y[0, 1:]])
    E_out = np.concatenate([s1.y[1], s2.y[1, 1:]])
    # Energy check: E_in - dU - E_out should be ~0 at every time
    resid = p["P"] * t - p["C"] * (T - p["T0"]) - E_out
    err_pct = 100 * np.max(np.abs(resid)) / (p["P"] * t[-1])
    over = np.nonzero(T > p["T_lim"])[0]
    return {
        "t": t, "T": T, "E_out": E_out, "err_pct": err_pct,
        "T_cut": s1.y[0, -1],
        "T_lift": float(np.interp(t_lift, t, T)),
        "T_peak": float(T[t >= t_cut].max()),
        "t_over": float(t[over[0]]) if over.size else None,
    }

def analytic_pad(t, p):
    """Exact solution with cooling on (benchmark for validation)."""
    G = conductance(p["UA"], p["mdot"], p["cp"])
    T_ss = p["T_in"] + p["P"] / G
    return T_ss + (p["T0"] - T_ss) * np.exp(-G * t / p["C"])

def margin_seconds(p, T_cut):
    """Adiabatic time from cutoff until T_lim."""
    return p["C"] * (p["T_lim"] - T_cut) / p["P"]