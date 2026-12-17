"""Launch game rules: missions (levels), pass/fail checks and scoring.

The physics comes from system_model.simulate. This file only decides whether a
simulated mission is a success, and why it failed if it did not. It has no
Streamlit or 3D code, so it can be tested on its own.

Failure modes (the first one to happen in time ends the run):
    overheat      electronics exceed the upper allowable temperature  (too little cooling)
    condensation  chassis / cold plate surface drops below the pad dew point
                  while the vehicle is on the ground                    (too much pre-chill)
    cold_soak     electronics drop below their lower allowable temperature (too much pre-chill)
    freeze        water coolant supply drops below 0 C in the cold plate   (setpoint too low)
"""
import numpy as np
from system_model import DEFAULTS, simulate

# Variables the player adjusts: key -> (label, min, max, step, display scale, help)
PLAYER_VARS = {
    "T_evap":   ("Chiller setpoint (evaporator) [C]", -10.0, 25.0, 0.5, 1.0,
                 "How cold the ground chiller runs. Lower = more pre-chill."),
    "t_pad":    ("Pre-chill duration on the pad [min]", 10.0, 120.0, 5.0, 60.0,
                 "How long coolant flows before the umbilical disconnects."),
    "mdot":     ("Coolant flow [g/s]", 1.0, 100.0, 1.0, 0.001,
                 "Mass flow through the cold plate while connected."),
    "Q_ch_max": ("Chiller capacity [W]", 100.0, 2000.0, 50.0, 1.0,
                 "Most heat the chiller can pull out of the coolant."),
    "m_pcm":    ("PCM mass [kg]", 0.0, 5.0, 0.1, 1.0,
                 "Phase change wax on the chassis. Heavier = less payload."),
    "T_melt":   ("PCM melt temperature [C]", 20.0, 60.0, 1.0, 1.0,
                 "Temperature where the PCM absorbs latent heat."),
    "UA_cp":    ("Cold plate UA [W/K]", 5.0, 150.0, 5.0, 1.0,
                 "Conductance between the cold plate wall and coolant."),
}

# Each level fixes the environment and the avionics; the player sets PLAYER_VARS.
LEVELS = {
    "1. Training day": dict(
        blurb="Mild, dry morning. Learn how pre-chill and PCM carry the avionics through ascent.",
        p=dict(T_amb=22.0, T_init=22.0, dew=6.0, P_pad=300.0, P_flight=450.0,
               t_gap=300.0, t_ascent=600.0, T_lim=50.0, T_min=5.0, Q_aero=1500.0),
        start=dict(T_evap=18.0, t_pad=1200.0, mdot=0.006, Q_ch_max=800.0, m_pcm=0.0,
                   T_melt=32.0, UA_cp=30.0)),
    "2. Humid afternoon": dict(
        blurb="Hot and sticky. Chill too hard and the cold plate sweats; too soft and you cook in ascent.",
        p=dict(T_amb=32.0, T_init=32.0, dew=21.0, P_pad=300.0, P_flight=450.0,
               t_gap=300.0, t_ascent=600.0, T_lim=50.0, T_min=10.0, Q_aero=1500.0),
        start=dict(T_evap=-2.0, t_pad=3600.0, mdot=0.010, Q_ch_max=800.0, m_pcm=1.5,
                   T_melt=32.0, UA_cp=30.0)),
    "3. Heavy payload": dict(
        blurb="A power-hungry payload pulls 650 W in flight. You need every joule of storage.",
        p=dict(T_amb=28.0, T_init=28.0, dew=12.0, P_pad=350.0, P_flight=650.0,
               t_gap=300.0, t_ascent=600.0, T_lim=55.0, T_min=5.0, Q_aero=2000.0),
        start=dict(T_evap=5.0, t_pad=3600.0, mdot=0.010, Q_ch_max=800.0, m_pcm=0.5,
                   T_melt=32.0, UA_cp=30.0)),
    "4. Long hold": dict(
        blurb=("Dry desert night. Avionics idle at 120 W during a range hold, the umbilical "
               "drops 15 minutes before liftoff, then the payload pulls 550 W."),
        p=dict(T_amb=26.0, T_init=26.0, dew=6.0, P_pad=120.0, P_flight=550.0,
               t_gap=900.0, t_ascent=600.0, T_lim=50.0, T_min=12.0, Q_aero=2000.0),
        start=dict(T_evap=12.0, t_pad=3600.0, mdot=0.010, Q_ch_max=800.0, m_pcm=0.0,
                   T_melt=32.0, UA_cp=30.0)),
}

FAIL_TEXT = {
    "overheat": ("Avionics overheated",
                 "Electronics passed {T_lim:.0f} C at {when}. The flight computer browned out "
                 "and range safety terminated the flight."),
    "overheat_pad": ("Over-temperature hold",
                     "Electronics passed {T_lim:.0f} C at {when}, before liftoff. Launch scrubbed."),
    "condensation": ("Condensation scrub",
                     "The cold plate reached {val:.2f} C, below the {dew:.1f} C dew point, at {when}. "
                     "Water condensed on the avionics and the launch was scrubbed."),
    "cold_soak": ("Cold-soak scrub",
                  "Electronics fell to {val:.1f} C, below their {T_min:.0f} C lower limit, at {when}. "
                  "Avionics out of their qualified range, launch scrubbed."),
    "freeze": ("Coolant froze",
               "Coolant supply reached {val:.2f} C at {when}. Water froze in the cold plate "
               "channels, flow stopped and the launch was scrubbed."),
}

HINTS = {
    "overheat": "Too little cooling. Pre-chill colder or longer, add PCM, or raise flow and cold plate UA.",
    "overheat_pad": "The pad loop cannot keep up. Raise flow, cold plate UA or chiller capacity.",
    "condensation": "Too much pre-chill. Raise the chiller setpoint or reduce flow so the plate stays above the dew point.",
    "cold_soak": "Too much pre-chill. Raise the chiller setpoint or shorten the pre-chill.",
    "freeze": "Setpoint is below water's freezing point at this flow. Raise the setpoint or the flow rate.",
}


def level_params(level, player):
    """Full parameter dict for system_model from a level and the player's settings."""
    lv = LEVELS[level]
    p = {**DEFAULTS, **lv["p"], **player}
    return p


def clock(t, t_lift):
    """Mission-clock string relative to liftoff, e.g. 'T-05:00' or 'T+02:10'."""
    d = t - t_lift
    sign = "+" if d >= 0 else "-"
    d = abs(d)
    return f"T{sign}{int(d // 60):02d}:{int(d % 60):02d}"


def evaluate(level, player, dt=1.0):
    """Run the mission and judge it. Returns (result dict, raw simulation)."""
    p = level_params(level, player)
    r = simulate(p, dt=dt)
    t = r["t"]
    t_lift = p["t_pad"] + p["t_gap"]
    ground = t < t_lift
    pad_flow = (t < p["t_pad"]) & (r["mdot"] > 0)

    events = []  # (time, code, value)
    over = np.nonzero(r["Te"] > p["T_lim"])[0]
    if over.size:
        ti = t[over[0]]
        events.append((ti, "overheat" if ti >= t_lift else "overheat_pad", r["Te"][over[0]]))
    cond = np.nonzero(ground & (r["Tc"] < p["dew"]))[0]
    if cond.size:
        events.append((t[cond[0]], "condensation", r["Tc"][cond[0]]))
    cold = np.nonzero(r["Te"] < p["T_min"])[0]
    if cold.size:
        events.append((t[cold[0]], "cold_soak", r["Te"][cold[0]]))
    frz = np.nonzero(pad_flow & (r["T2"] < 0.0))[0]
    if frz.size:
        events.append((t[frz[0]], "freeze", r["T2"][frz[0]]))
    events.sort(key=lambda e: e[0])

    Tc_ground_min = float(r["Tc"][ground].min())
    Te_min = float(r["Te"].min())
    T2_min = float(r["T2"][pad_flow].min()) if pad_flow.any() else float("nan")
    hot_margin = p["T_lim"] - float(r["Te"].max())
    cold_margins = [Tc_ground_min - p["dew"], Te_min - p["T_min"]]
    if pad_flow.any():
        cold_margins.append(T2_min)
    cold_margin = float(min(cold_margins))

    res = dict(level=level, t_lift=t_lift, t_end=float(t[-1]),
               Te_peak=float(r["Te"].max()), Te_lift=float(np.interp(t_lift, t, r["Te"])),
               Tc_ground_min=Tc_ground_min, Te_min=Te_min, T2_min=T2_min,
               melt_max=float(r["melt"].max()),
               hot_margin=hot_margin, cold_margin=cold_margin,
               E_chill_kWh=r["summary"]["E_chill_kWh"], W_pump=r["summary"]["W_pump"],
               err_pct=r["summary"]["err_pct"])

    if events:
        t_fail, code, val = events[0]
        title, msg = FAIL_TEXT[code]
        res.update(success=False, code=code, t_fail=float(t_fail), title=title,
                   message=msg.format(T_lim=p["T_lim"], T_min=p["T_min"], dew=p["dew"],
                                      val=val, when=clock(t_fail, t_lift)),
                   hint=HINTS[code], score=0, stars=0)
    else:
        res.update(success=True, code="success", t_fail=None, title="Mission success",
                   message=(f"Avionics stayed between limits all the way to orbit insertion. "
                            f"Peak {res['Te_peak']:.1f} C, hot margin {hot_margin:.1f} K, "
                            f"cold margin {cold_margin:.1f} K."),
                   hint="Now try to win with less PCM mass and less chiller energy.")
        res.update(score_parts(res, p))
    return res, r


def score_parts(res, p):
    """0-100 score: safety margins (50), PCM mass saved (30), chiller energy saved (20)."""
    safety = 25 * min(max(res["hot_margin"], 0), 5) / 5 + 25 * min(max(res["cold_margin"], 0), 5) / 5
    mass = 30 * (1 - min(p["m_pcm"], 5.0) / 5.0)
    energy = 20 * (1 - min(res["E_chill_kWh"], 1.0) / 1.0)
    score = int(round(safety + mass + energy))
    stars = 3 if score >= 75 else 2 if score >= 55 else 1
    return dict(score=score, stars=stars,
                score_breakdown=dict(safety=round(safety, 1), mass=round(mass, 1),
                                     energy=round(energy, 1)))


def playback_series(r, p, n_pad=120, n_gap=60, n_asc=180):
    """Downsample a run for the 3D animation, with more points around liftoff and ascent."""
    t = r["t"]
    t_cut = p["t_pad"]
    t_lift = t_cut + p["t_gap"]
    t_end = t_lift + p["t_ascent"]
    parts = [np.linspace(0, t_cut, n_pad, endpoint=False)]
    if p["t_gap"] > 0:
        parts.append(np.linspace(t_cut, t_lift, n_gap, endpoint=False))
    parts.append(np.linspace(t_lift, t_end, n_asc))
    ts = np.concatenate(parts)
    keys = ["Te", "Tc", "Tw", "Tr", "T2", "melt", "mdot", "Q_aero", "Q_ch", "P"]
    out = {"t": [round(float(x), 2) for x in ts]}
    for k in keys:
        out[k] = [round(float(v), 3) for v in np.interp(ts, t, np.nan_to_num(r[k]))]
    return out
