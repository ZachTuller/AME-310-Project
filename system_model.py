"""Full system thermal model: avionics, cold plate, PCM, compartment, ground loop.

Control masses (lumped, uniform temperature, each has a first-law balance):
    electronics (Te), chassis + cold plate (Tc), PCM pack (enthalpy H),
    compartment wall (Tw), ground coolant reservoir (Tr)
Flow devices (SSSF, no storage, steady energy balance at every instant):
    pump, chiller evaporator, cold plate coolant passage

Timeline:
    pad    : 0 .. t_pad                 umbilical connected, coolant flowing
    gap    : t_pad .. t_pad + t_gap     umbilical off, still on the pad
    ascent : t_lift .. t_end            flight power, aero heating on the wall

Units: SI throughout, temperatures in C inside the model (K for entropy and COP).
"""
import numpy as np

K = 273.15

DEFAULTS = dict(
    # timeline [s]
    t_pad=3600.0, t_gap=300.0, t_ascent=600.0,
    # heat loads [W]
    P_pad=300.0, P_flight=450.0,
    # electronics and chassis
    C_e=4000.0,      # electronics heat capacity [J/K]
    UA_ec=40.0,      # electronics to chassis conductance [W/K]
    C_c=12000.0,     # chassis + cold plate heat capacity [J/K]
    # cold plate
    UA_cp=30.0,      # cold plate wall to coolant [W/K]
    # coolant loop (water)
    mdot=0.010, cp=4180.0, rho=998.0,
    k_loop=2e14,     # loop resistance, dP = k * Vdot^2 [Pa s^2/m^6]
    eta_pump=0.5,
    M_res=5.0,       # reservoir coolant mass [kg]
    UA_res=3.0,      # reservoir + lines heat gain from ambient [W/K]
    # chiller (evaporator modeled as a heat exchanger at T_evap)
    T_evap=5.0, UA_ch=60.0, Q_ch_max=800.0,
    f_carnot=0.4,    # chiller COP as a fraction of the Carnot COP
    # phase change material
    m_pcm=1.5, L_pcm=200e3, T_melt=32.0, cp_pcm=2000.0, UA_pcm=80.0,
    # compartment wall and environment
    C_w=20000.0, UA_cw=2.0, UA_wa=20.0, T_amb=30.0,
    Q_aero=1500.0,   # peak aero heating into the wall [W]
    aero_frac=0.4,   # fraction of ascent with aero heating
    # initial condition, limits
    T_init=30.0, T_lim=50.0, dew=12.0,
)

STATE = ["Te", "Tc", "Tr", "Tw", "H", "E_net", "E_chill", "S_gen"]


# ---------- component relations ----------

def eps_isothermal(UA, mdot, cp):
    """eps-NTU for a stream exchanging heat with a uniform-temperature wall."""
    if mdot <= 0:
        return 0.0
    return 1.0 - np.exp(-UA / (mdot * cp))


def pump(mdot, p):
    """Shaft power and pressure rise. dP = k Vdot^2, W = Vdot dP / eta."""
    V = mdot / p["rho"]
    dP = p["k_loop"] * V**2
    return V * dP / p["eta_pump"], dP


def chiller_cop(p):
    """COP = f * Carnot COP, condenser assumed 10 K above ambient."""
    Te = p["T_evap"] + K
    Tcond = p["T_amb"] + 10.0 + K
    return p["f_carnot"] * Te / max(Tcond - Te, 1e-6)


def pcm_T(h, p):
    """Enthalpy method: specific enthalpy h [J/kg] (0 at 0 C solid) -> T [C]."""
    hs = p["cp_pcm"] * p["T_melt"]
    if h < hs:
        return h / p["cp_pcm"]
    if h < hs + p["L_pcm"]:
        return p["T_melt"]
    return p["T_melt"] + (h - hs - p["L_pcm"]) / p["cp_pcm"]


def pcm_h(T, p):
    """Inverse of pcm_T for an initial state (solid below T_melt, liquid above)."""
    if T < p["T_melt"]:
        return p["cp_pcm"] * T
    return p["cp_pcm"] * p["T_melt"] + p["L_pcm"] + p["cp_pcm"] * (T - p["T_melt"])


def melt_fraction(h, p):
    hs = p["cp_pcm"] * p["T_melt"]
    return float(np.clip((h - hs) / p["L_pcm"], 0.0, 1.0))


def phase(t, p):
    if t < p["t_pad"]:
        return "pad"
    if t < p["t_pad"] + p["t_gap"]:
        return "gap"
    return "ascent"


def aero_heat(t, p):
    """Idealized aero heating pulse: Q_aero * sin^2 over the first aero_frac of ascent."""
    t_lift = p["t_pad"] + p["t_gap"]
    dur = p["aero_frac"] * p["t_ascent"]
    tau = (t - t_lift) / dur if dur > 0 else -1
    if 0.0 <= tau <= 1.0:
        return p["Q_aero"] * np.sin(np.pi * tau) ** 2
    return 0.0


# ---------- system equations ----------

def flows(t, y, p, ph=None):
    """All heat flows and component states at time t. ph forces the phase."""
    Te, Tc, Tr, Tw, H = y[:5]
    ph = ph or phase(t, p)
    cp = p["cp"]
    cooling = ph == "pad" and p["mdot"] > 0
    mdot = p["mdot"] if cooling else 0.0
    P = p["P_flight"] if ph == "ascent" else p["P_pad"]

    if cooling:
        W_pump, dP = pump(mdot, p)
        T1 = Tr + W_pump / (mdot * cp)                       # pump outlet
        e_ch = eps_isothermal(p["UA_ch"], mdot, cp)
        Q_ch = min(p["Q_ch_max"], max(0.0, e_ch * mdot * cp * (T1 - p["T_evap"])))
        T2 = T1 - Q_ch / (mdot * cp)                         # supply to vehicle
        e_cp = eps_isothermal(p["UA_cp"], mdot, cp)
        Q_cp = e_cp * mdot * cp * (Tc - T2)
        T3 = T2 + Q_cp / (mdot * cp)                         # return to reservoir
    else:
        W_pump = dP = Q_ch = Q_cp = e_cp = 0.0
        T1 = T2 = T3 = Tr

    W_ch = Q_ch / chiller_cop(p) if Q_ch > 0 else 0.0
    Q_ec = p["UA_ec"] * (Te - Tc)
    if p["m_pcm"] > 0:
        Tp = pcm_T(H / p["m_pcm"], p)
        Q_pcm = p["UA_pcm"] * (Tc - Tp)
        melt = melt_fraction(H / p["m_pcm"], p)
    else:
        Tp, Q_pcm, melt = np.nan, 0.0, 0.0
    Q_cw = p["UA_cw"] * (Tc - Tw)
    Q_wa = p["UA_wa"] * (p["T_amb"] - Tw) if ph != "ascent" else 0.0
    Q_ra = p["UA_res"] * (p["T_amb"] - Tr)
    Q_aero = aero_heat(t, p) if ph == "ascent" else 0.0

    return dict(P=P, mdot=mdot, W_pump=W_pump, dP=dP, Q_ch=Q_ch, W_ch=W_ch,
                Q_cp=Q_cp, eps_cp=e_cp, Q_ec=Q_ec, Q_pcm=Q_pcm, Q_cw=Q_cw,
                Q_wa=Q_wa, Q_ra=Q_ra, Q_aero=Q_aero, Tp=Tp, melt=melt,
                T1=T1, T2=T2, T3=T3)


def rhs(t, y, p, ph=None):
    f = flows(t, y, p, ph)
    Te, Tc, Tr, Tw = y[:4]
    cp = p["cp"]
    dTe = (f["P"] - f["Q_ec"]) / p["C_e"]
    dTc = (f["Q_ec"] - f["Q_cp"] - f["Q_pcm"] - f["Q_cw"]) / p["C_c"]
    dTr = (f["mdot"] * cp * (f["T3"] - Tr) + f["Q_ra"]) / (p["M_res"] * cp)
    dTw = (f["Q_cw"] + f["Q_wa"] + f["Q_aero"]) / p["C_w"]
    dH = f["Q_pcm"]
    # net energy crossing the system boundary (for the first-law check)
    dE = f["P"] + f["W_pump"] + f["Q_ra"] + f["Q_wa"] + f["Q_aero"] - f["Q_ch"]
    # entropy generated by heat transfer across finite temperature differences
    TeK, TcK, TwK = Te + K, Tc + K, Tw + K
    dS = f["Q_ec"] * (1 / TcK - 1 / TeK) + f["Q_cw"] * (1 / TwK - 1 / TcK)
    if p["m_pcm"] > 0:
        dS += f["Q_pcm"] * (1 / (f["Tp"] + K) - 1 / TcK)
    if f["mdot"] > 0:
        dS += f["mdot"] * cp * np.log((f["T3"] + K) / (f["T2"] + K)) - f["Q_cp"] / TcK
    return np.array([dTe, dTc, dTr, dTw, dH, dE, f["W_ch"], dS])


def internal_energy(y, p):
    """Stored energy relative to 0 C [J]."""
    Te, Tc, Tr, Tw, H = y[:5]
    return p["C_e"] * Te + p["C_c"] * Tc + p["M_res"] * p["cp"] * Tr + p["C_w"] * Tw + H


def simulate(p, dt=1.0):
    """Classic RK4, integrated phase by phase so no step straddles a switch."""
    p = {**DEFAULTS, **p}
    T0 = p["T_init"]
    y = np.array([T0, T0, T0, T0,
                  p["m_pcm"] * pcm_h(T0, p) if p["m_pcm"] > 0 else 0.0,
                  0.0, 0.0, 0.0])
    U0 = internal_energy(y, p)
    t_cut = p["t_pad"]
    t_lift = t_cut + p["t_gap"]
    t_end = t_lift + p["t_ascent"]

    ts, ys, ps = [0.0], [y.copy()], ["pad"]
    t = 0.0
    for ph, t_stop in (("pad", t_cut), ("gap", t_lift), ("ascent", t_end)):
        span = t_stop - t
        if span <= 0:
            continue
        n = max(1, int(np.ceil(span / dt)))
        h = span / n
        for _ in range(n):
            k1 = rhs(t, y, p, ph)
            k2 = rhs(t + h / 2, y + h / 2 * k1, p, ph)
            k3 = rhs(t + h / 2, y + h / 2 * k2, p, ph)
            k4 = rhs(t + h, y + h * k3, p, ph)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += h
            ts.append(t)
            ys.append(y.copy())
            ps.append(ph)

    t = np.array(ts)
    Y = np.array(ys)
    out = {"t": t, "phase": np.array(ps)}
    for i, name in enumerate(STATE):
        out[name] = Y[:, i]
    fl = [flows(ti, yi, p, phi) for ti, yi, phi in zip(t, Y, ps)]
    for key in fl[0]:
        out[key] = np.array([f[key] for f in fl])

    U = np.array([internal_energy(yi, p) for yi in Y])
    resid = (U - U0) - out["E_net"]
    scale = max(p["P_pad"], p["P_flight"]) * t[-1]
    over = np.nonzero(out["Te"] > p["T_lim"])[0]
    flight = t >= t_cut
    out["summary"] = {
        "Te_peak": float(out["Te"].max()),
        "Te_peak_flight": float(out["Te"][flight].max()),
        "Te_cut": float(np.interp(t_cut, t, out["Te"])),
        "Te_lift": float(np.interp(t_lift, t, out["Te"])),
        "margin_K": float(p["T_lim"] - out["Te"].max()),
        "t_over": float(t[over[0]]) if over.size else None,
        "melt_max": float(out["melt"].max()),
        "T_supply_min": float(out["T2"][t < t_cut].min()) if p["mdot"] > 0 else float("nan"),
        "E_chill_kWh": float(out["E_chill"][-1] / 3.6e6),
        "W_pump": float(pump(p["mdot"], p)[0]),
        "S_gen": float(out["S_gen"][-1]),
        "err_pct": float(100 * np.max(np.abs(resid)) / scale),
        "COP": float(chiller_cop(p)),
    }
    out["p"] = p
    return out
