import numpy as np
from scipy.optimize import brentq

def effectiveness(UA, mdot, cp):
    """Single-stream eps-NTU: isothermal solid side."""
    if mdot <= 0:
        return 0.0
    return 1.0 - np.exp(-UA / (mdot * cp))

def conductance(UA, mdot, cp):
    """Effective conductance G = eps * mdot * cp  [W/K]."""
    return effectiveness(UA, mdot, cp) * mdot * cp

def cold_plate(T_box, T_in, mdot, cp, UA):
    """SSSF energy balance. Returns Q [W], T_out [C], eps."""
    eps = effectiveness(UA, mdot, cp)
    Q = eps * mdot * cp * (T_box - T_in)
    T_out = T_in + Q / (mdot * cp) if mdot > 0 else T_in
    return Q, T_out, eps

def pump_power(mdot, rho, k_loop, eta):
    """W = Vdot * dP / eta with dP = k * Vdot^2 (turbulent loop)."""
    V = mdot / rho
    dP = k_loop * V**2
    return V * dP / eta, dP

def required_flow(P, T_target, T_in, cp, UA, mdot_max=1.0):
    """Smallest mdot giving pad steady state <= T_target. None if impossible."""
    if T_target <= T_in:
        return None
    G_req = P / (T_target - T_in)
    if G_req >= UA:            # convective limit: no flow rate is enough
        return None
    f = lambda m: conductance(UA, m, cp) - G_req
    return brentq(f, 1e-7, mdot_max) if f(mdot_max) > 0 else None