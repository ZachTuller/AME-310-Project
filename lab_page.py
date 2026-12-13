import numpy as np
import plotly.graph_objects as go
import streamlit as st
from properties import COOLANTS
from transient import simulate, analytic_pad
from sssf import required_flow, effectiveness
from missions import MISSIONS, score


def render():
    """Original Pad Cooling Lab (single-node model)."""
    st.title("Avionics pad cooling and pre-chill lab")
    mode = st.sidebar.radio("Mode", ["Free play", "Mission", "Comparison"])

    s = st.sidebar
    cp = COOLANTS["water"]["cp"]
    p = dict(
        P=s.slider("Avionics power [W]", 50, 1000, 300),
        mdot=s.slider("Coolant flow [g/s]", 1, 100, 10) / 1000,
        T_in=s.slider("Coolant inlet [C]", 0.0, 30.0, 18.0),
        UA=s.slider("Cold plate UA [W/K]", 5, 100, 30),
        C=s.slider("Box capacitance [kJ/K]", 3.0, 40.0, 15.0) * 1000,
        t_gap=s.slider("Cutoff to liftoff gap [s]", 0, 600, 300),
        t_ascent=s.slider("Ascent [s]", 120, 1200, 600),
        T_lim=s.slider("Allowable box T [C]", 30, 85, 50),
        cp=cp, T0=25.0, t_pad=3600.0, UA_leak=0.3, T_wall=20.0,
    )
    dew = s.slider("Pad dew point [C]", 0.0, 25.0, 12.0)

    def plot(cases):
        fig = go.Figure()
        for name, r in cases:
            fig.add_scatter(x=r["t"], y=r["T"], name=name)
        fig.add_hline(y=p["T_lim"], line_dash="dash", annotation_text="limit")
        fig.update_layout(xaxis_title="time [s]", yaxis_title="box T [C]")
        st.plotly_chart(fig, width="stretch")

    res = simulate(p)
    if p["T_in"] < dew:
        st.warning("Inlet below dew point: condensation risk on the cold plate.")
    if res["t_over"] is not None:
        st.error(f"Limit exceeded at t = {res['t_over']:.0f} s")

    if mode == "Comparison":
        off = st.slider("Pre-chill offset for case B [K]", 0.0, 12.0, 6.0)
        resB = simulate({**p, "T_in": p["T_in"] - off})
        plot([("A", res), ("B pre-chilled", resB)])
        st.metric("Peak flight T, A vs B",
                  f"{res['T_peak']:.1f} C", f"{resB['T_peak'] - res['T_peak']:.1f} K")
    else:
        plot([("box", res)])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Box at liftoff", f"{res['T_lift']:.1f} C")
    c2.metric("Peak in flight", f"{res['T_peak']:.1f} C")
    c3.metric("Effectiveness", f"{effectiveness(p['UA'], p['mdot'], cp):.2f}")
    c4.metric("Energy balance error", f"{res['err_pct']:.2e} %")

    T_target = p["T_lim"] - p["P"] * (p["t_gap"] + p["t_ascent"]) / p["C"]
    m_req = required_flow(p["P"], T_target, p["T_in"], cp, p["UA"])
    st.write("Minimum flow:", "not reachable (convective limit)"
             if m_req is None else f"{m_req*1000:.1f} g/s")

    if mode == "Mission":
        st.subheader(st.selectbox("Mission", list(MISSIONS)))
        sc = score(res, p, dew)
        st.json(sc)

    with st.expander("Validation: numeric vs analytic pad solution"):
        tt = res["t"][res["t"] <= p["t_pad"]]
        TT = res["T"][: len(tt)]
        err = np.max(np.abs(TT - analytic_pad(tt, p)))
        st.write(f"Max |numeric - analytic| = {err:.2e} K")
