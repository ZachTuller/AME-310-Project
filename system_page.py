import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scene3d import build_html, diagram_series, show
from system_model import DEFAULTS, chiller_cop, simulate

PRESETS = {
    "Baseline": {},
    "No PCM": {"m_pcm": 0.0},
    "Hot pad day": {"T_amb": 40.0, "T_init": 38.0},
    "High-power payload": {"P_flight": 700.0},
    "Undersized chiller": {"Q_ch_max": 250.0},
    "Short hold, long gap": {"t_pad": 1200.0, "t_gap": 600.0},
}

SWEEPS = {
    "PCM mass [kg]": ("m_pcm", np.linspace(0, 4, 11)),
    "Coolant flow [g/s]": ("mdot", np.linspace(0.002, 0.05, 11)),
    "Chiller evaporator T [C]": ("T_evap", np.linspace(-5, 20, 11)),
    "Electronics-chassis UA [W/K]": ("UA_ec", np.linspace(10, 150, 11)),
    "Cutoff to liftoff gap [s]": ("t_gap", np.linspace(0, 900, 11)),
    "Flight power [W]": ("P_flight", np.linspace(200, 900, 11)),
}

PHASE_COLORS = {"pad": "rgba(60,130,200,0.08)", "gap": "rgba(200,160,40,0.10)",
                "ascent": "rgba(200,60,60,0.08)"}


@st.cache_data(show_spinner=False)
def run(params):
    return simulate(dict(params))


@st.cache_data(show_spinner=False)
def sweep(params, key, values):
    peaks, melts = [], []
    for v in values:
        s = simulate({**dict(params), key: float(v)})["summary"]
        peaks.append(s["Te_peak"])
        melts.append(s["melt_max"])
    return peaks, melts


def shade_phases(fig, p):
    t_cut = p["t_pad"]
    t_lift = t_cut + p["t_gap"]
    t_end = t_lift + p["t_ascent"]
    for name, a, b in (("pad", 0, t_cut), ("gap", t_cut, t_lift), ("ascent", t_lift, t_end)):
        if b > a:
            fig.add_vrect(x0=a, x1=b, fillcolor=PHASE_COLORS[name], line_width=0,
                          annotation_text=name, annotation_position="top left")


def controls(preset):
    base = {**DEFAULTS, **PRESETS[preset]}
    s = st.sidebar
    p = {}

    def sl(label, key, lo, hi, step, scale=1.0):
        p[key] = st.slider(label, lo, hi, float(base[key] / scale), step,
                          key=f"sys_{key}_{preset}") * scale

    with s.expander("Mission timeline", expanded=True):
        sl("Pad cooling time [s]", "t_pad", 600.0, 7200.0, 60.0)
        sl("Cutoff to liftoff gap [s]", "t_gap", 0.0, 900.0, 30.0)
        sl("Ascent duration [s]", "t_ascent", 120.0, 1200.0, 30.0)
    with s.expander("Avionics", expanded=True):
        sl("Pad power [W]", "P_pad", 50.0, 1000.0, 10.0)
        sl("Flight power [W]", "P_flight", 50.0, 1200.0, 10.0)
        sl("Electronics capacitance [kJ/K]", "C_e", 0.5, 20.0, 0.5, 1000.0)
        sl("Electronics to chassis UA [W/K]", "UA_ec", 5.0, 200.0, 5.0)
        sl("Chassis capacitance [kJ/K]", "C_c", 2.0, 40.0, 1.0, 1000.0)
        sl("Allowable electronics T [C]", "T_lim", 30.0, 85.0, 1.0)
    with s.expander("Cold plate and coolant loop"):
        sl("Coolant flow [g/s]", "mdot", 0.0, 100.0, 1.0, 0.001)
        sl("Cold plate UA [W/K]", "UA_cp", 5.0, 150.0, 5.0)
        sl("Reservoir mass [kg]", "M_res", 1.0, 30.0, 1.0)
        sl("Pump efficiency [-]", "eta_pump", 0.1, 0.9, 0.05)
    with s.expander("Ground chiller"):
        sl("Evaporator temperature [C]", "T_evap", -10.0, 25.0, 0.5)
        sl("Chiller capacity [W]", "Q_ch_max", 0.0, 2000.0, 50.0)
        sl("Chiller UA [W/K]", "UA_ch", 10.0, 200.0, 5.0)
        sl("Fraction of Carnot COP [-]", "f_carnot", 0.1, 0.8, 0.05)
    with s.expander("Phase change material"):
        sl("PCM mass [kg]", "m_pcm", 0.0, 5.0, 0.1)
        sl("Melt temperature [C]", "T_melt", 20.0, 60.0, 1.0)
        sl("Latent heat [kJ/kg]", "L_pcm", 50.0, 300.0, 10.0, 1000.0)
        sl("PCM to chassis UA [W/K]", "UA_pcm", 5.0, 200.0, 5.0)
    with s.expander("Environment"):
        sl("Pad ambient [C]", "T_amb", 0.0, 45.0, 1.0)
        sl("Initial temperature [C]", "T_init", 0.0, 45.0, 1.0)
        sl("Pad dew point [C]", "dew", 0.0, 25.0, 0.5)
        sl("Peak aero heating into wall [W]", "Q_aero", 0.0, 5000.0, 100.0)
        sl("Chassis to wall UA [W/K]", "UA_cw", 0.0, 20.0, 0.5)
    return {**base, **p}


def diagram_html(r, p):
    """3D clickable diagram data for the current run."""
    ser = diagram_series(r)
    t_sel = p["t_pad"] - 60.0
    start = int(np.argmin(np.abs(np.asarray(ser["t"]) - t_sel)))
    keys = ("t_pad", "t_gap", "t_ascent", "m_pcm", "T_melt", "T_evap", "Q_ch_max", "T_amb",
            "T_lim", "dew", "Q_aero")
    data = dict(series=ser, start_index=start, p={**{k: p[k] for k in keys}, "COP": chiller_cop(p)})
    return build_html("diagram_scene.html", data)


def render():
    st.title("Full system model")
    st.caption("Avionics, cold plate, PCM, compartment wall and ground coolant loop "
               "simulated together from pad cooling through ascent.")

    preset = st.sidebar.selectbox("Scenario preset", list(PRESETS))
    p = controls(preset)
    r = run(tuple(sorted(p.items())))
    s = r["summary"]
    t = r["t"]
    t_cut = p["t_pad"]
    t_lift = t_cut + p["t_gap"]

    # status messages
    if s["t_over"] is not None:
        st.error(f"Electronics exceed {p['T_lim']:.0f} C at t = {s['t_over']:.0f} s "
                 f"({s['t_over'] - t_lift:+.0f} s from liftoff).")
    else:
        st.success(f"Electronics stay below the limit. Margin {s['margin_K']:.1f} K.")
    if p["mdot"] > 0 and s["T_supply_min"] < p["dew"]:
        st.warning(f"Coolant supply reaches {s['T_supply_min']:.1f} C, below the "
                   f"{p['dew']:.1f} C dew point: condensation risk on the cold plate.")
    if p["mdot"] > 0 and np.any(r["Q_ch"] >= p["Q_ch_max"] - 1e-6):
        st.info("Chiller hit its capacity limit for part of the pad phase.")

    c = st.columns(5)
    c[0].metric("Peak electronics T", f"{s['Te_peak']:.1f} C", f"{-s['margin_K']:+.1f} K vs limit",
                delta_color="inverse")
    c[1].metric("Electronics at liftoff", f"{s['Te_lift']:.1f} C")
    c[2].metric("Max PCM melted", f"{100*s['melt_max']:.0f} %")
    c[3].metric("Chiller electricity", f"{1000*s['E_chill_kWh']:.0f} Wh", f"COP {s['COP']:.2f}",
                delta_color="off")
    c[4].metric("Energy balance error", f"{s['err_pct']:.1e} %")

    tab2, tab1, tab3, tab4 = st.tabs(["3D system diagram", "Temperatures",
                                      "Heat flows and energy", "Design sweep"])

    with tab1:
        fig = go.Figure()
        shade_phases(fig, p)
        for key, name in (("Te", "Electronics"), ("Tc", "Chassis + cold plate"),
                          ("Tp", "PCM"), ("Tw", "Compartment wall"), ("Tr", "Reservoir")):
            if key == "Tp" and p["m_pcm"] <= 0:
                continue
            fig.add_scatter(x=t, y=r[key], name=name)
        fig.add_scatter(x=t[t < t_cut], y=r["T2"][t < t_cut], name="Coolant supply",
                        line=dict(dash="dot"))
        fig.add_hline(y=p["T_lim"], line_dash="dash", annotation_text="limit")
        fig.update_layout(xaxis_title="time [s]", yaxis_title="temperature [C]",
                          height=480, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
        if p["m_pcm"] > 0:
            fig2 = go.Figure()
            shade_phases(fig2, p)
            fig2.add_scatter(x=t, y=100 * r["melt"], name="PCM melted", fill="tozeroy")
            fig2.update_layout(xaxis_title="time [s]", yaxis_title="melted [%]", height=260,
                               yaxis_range=[0, 105])
            st.plotly_chart(fig2, width="stretch")

    with tab2:
        st.caption("Every part of the model in 3D. Click a part (or its label) for a short "
                   "explanation, its governing equation and its live values. Use Play or the "
                   "time slider to watch the pad, umbilical release and ascent. Colors are "
                   "temperatures; moving dots are coolant flow and heat flow.")
        show(diagram_html(r, p), 660)
        st.caption("Each steady-flow device satisfies Q + W = mdot cp (T out - T in) at every "
                   "instant; click the pump, chiller or cold plate passage to see its inlet and "
                   "outlet temperatures.")

    with tab3:
        fig = go.Figure()
        shade_phases(fig, p)
        for key, name in (("P", "Avionics power"), ("Q_ec", "Electronics to chassis"),
                          ("Q_cp", "Removed by cold plate"), ("Q_ch", "Removed by chiller"),
                          ("Q_pcm", "Into PCM"), ("Q_aero", "Aero heating on wall"),
                          ("Q_cw", "Chassis to wall")):
            fig.add_scatter(x=t, y=r[key], name=name)
        fig.update_layout(xaxis_title="time [s]", yaxis_title="heat rate [W]", height=460,
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")

        dt = np.diff(t)
        def integ(key):
            return float(np.sum(0.5 * (r[key][1:] + r[key][:-1]) * dt) / 1e3)
        ledger = pd.DataFrame({
            "Energy term": ["Avionics dissipation", "Pump work", "Ambient gain (reservoir)",
                            "Ambient gain (wall, on pad)", "Aero heating",
                            "Removed by chiller", "Stored in PCM (net)"],
            "kJ": [integ("P"), integ("W_pump"), integ("Q_ra"), integ("Q_wa"),
                   integ("Q_aero"), -integ("Q_ch"), (r["H"][-1] - r["H"][0]) / 1e3],
        })
        a, b = st.columns([3, 2])
        a.dataframe(ledger.round(1), hide_index=True, width="stretch")
        b.metric("Entropy generated (heat transfer)", f"{s['S_gen']:.1f} J/K")
        b.metric("Pump power", f"{s['W_pump']:.2f} W")
        b.metric("Electronics at umbilical cutoff", f"{s['Te_cut']:.1f} C")

    with tab4:
        label = st.selectbox("Parameter to sweep", list(SWEEPS))
        key, values = SWEEPS[label]
        params = tuple(sorted(p.items()))
        with st.spinner("Running sweep..."):
            peaks, melts = sweep(params, key, tuple(values))
        x = values * 1000 if key == "mdot" else values
        fig = go.Figure()
        fig.add_scatter(x=x, y=peaks, mode="lines+markers", name="peak electronics T")
        fig.add_hline(y=p["T_lim"], line_dash="dash", annotation_text="limit")
        cur = p[key] * 1000 if key == "mdot" else p[key]
        fig.add_vline(x=cur, line_dash="dot", annotation_text="current")
        fig.update_layout(xaxis_title=label, yaxis_title="peak electronics T [C]", height=420)
        st.plotly_chart(fig, width="stretch")
        ok = [xv for xv, pk in zip(x, peaks) if pk <= p["T_lim"]]
        st.write(f"Values that meet the limit: {', '.join(f'{v:g}' for v in ok) if ok else 'none in this range'}")
