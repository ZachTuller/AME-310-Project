"""Launch Day: 3D game built on the full system model.

The player sets the pre-chill plan, presses Launch, and the Python model decides the
outcome. The 3D scene (game_scene.html) only plays back the result.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from game_rules import LEVELS, PLAYER_VARS, evaluate, level_params, playback_series
from scene3d import build_html, show


@st.cache_data(show_spinner=False)
def run_mission(level, player_items):
    res, r = evaluate(level, dict(player_items))
    p = level_params(level, dict(player_items))
    keep = {k: r[k] for k in ("t", "Te", "Tc", "T2", "melt", "mdot")}
    return res, keep, playback_series(r, p), p


def scene_data(level, p, mode, res=None, series=None):
    lv = LEVELS[level]
    d = dict(mode=mode,
             level=dict(name=level, blurb=lv["blurb"], T_lim=p["T_lim"], T_min=p["T_min"], dew=p["dew"]),
             p=dict(t_pad=p["t_pad"], t_gap=p["t_gap"], t_ascent=p["t_ascent"]))
    if mode == "run":
        d["result"], d["series"] = res, series
    return d


def conditions_table(p):
    rows = [
        ("Pad ambient / dew point", f"{p['T_amb']:.0f} C / {p['dew']:.0f} C"),
        ("Avionics power, pad / flight", f"{p['P_pad']:.0f} W / {p['P_flight']:.0f} W"),
        ("Allowable electronics range", f"{p['T_min']:.0f} to {p['T_lim']:.0f} C"),
        ("Umbilical release before liftoff", f"{p['t_gap'] / 60:.0f} min"),
        ("Ascent / peak aero heating", f"{p['t_ascent'] / 60:.0f} min / {p['Q_aero']:.0f} W"),
    ]
    return pd.DataFrame(rows, columns=["Mission condition (fixed)", "Value"])


def results_chart(keep, p, res):
    t = keep["t"]
    t_lift = p["t_pad"] + p["t_gap"]
    x = (t - t_lift) / 60.0
    fig = go.Figure()
    fig.add_vrect(x0=x[0], x1=-p["t_gap"] / 60, fillcolor="rgba(60,130,200,0.08)", line_width=0,
                  annotation_text="pre-chill", annotation_position="top left")
    if p["t_gap"] > 0:
        fig.add_vrect(x0=-p["t_gap"] / 60, x1=0, fillcolor="rgba(200,160,40,0.12)", line_width=0,
                      annotation_text="released", annotation_position="top left")
    fig.add_vrect(x0=0, x1=x[-1], fillcolor="rgba(200,60,60,0.07)", line_width=0,
                  annotation_text="ascent", annotation_position="top left")
    fig.add_scatter(x=x, y=keep["Te"], name="Electronics", line=dict(width=3))
    fig.add_scatter(x=x, y=keep["Tc"], name="Cold plate / chassis")
    pad = t < p["t_pad"]
    fig.add_scatter(x=x[pad], y=keep["T2"][pad], name="Coolant supply", line=dict(dash="dot"))
    fig.add_hline(y=p["T_lim"], line_dash="dash", line_color="#d9534f", annotation_text="upper limit")
    fig.add_hline(y=p["T_min"], line_dash="dash", line_color="#5b8def", annotation_text="lower limit")
    fig.add_hline(y=p["dew"], line_dash="dot", line_color="#17a2b8", annotation_text="dew point")
    fig.add_hline(y=0, line_dash="dot", line_color="#9aa", annotation_text="water freezes")
    if not res["success"]:
        xf = (res["t_fail"] - t_lift) / 60
        fig.add_vline(x=xf, line_color="#d9534f", annotation_text=res["title"])
    fig.update_layout(xaxis_title="minutes from liftoff", yaxis_title="temperature [C]", height=420,
                      legend=dict(orientation="h", y=-0.22), margin=dict(t=30))
    return fig


def render():
    st.title("Launch Day: avionics thermal challenge")
    st.caption("Plan the pre-chill, press Launch, and keep the avionics inside their limits from the "
               "pad to orbit. Chill too little and they overheat in ascent. Chill too much and "
               "the cold plate sweats, the coolant freezes, or the electronics get too cold.")

    level = st.selectbox("Mission", list(LEVELS), key="game_level")
    lv = LEVELS[level]
    st.info(lv["blurb"])

    left, right = st.columns([1, 2.4], gap="medium")
    with left:
        base_p = level_params(level, lv["start"])
        st.dataframe(conditions_table(base_p), hide_index=True, width="stretch")
        with st.form(f"plan_{level}"):
            st.markdown("**Your pre-chill plan**")
            player = {}
            for key, (label, lo, hi, step, scale, helptext) in PLAYER_VARS.items():
                val = st.slider(label, lo, hi, float(lv["start"][key] / scale), step,
                                help=helptext, key=f"g_{level}_{key}")
                player[key] = val * scale
            launched = st.form_submit_button("LAUNCH", type="primary", width="stretch")
        with st.expander("How to play"):
            st.markdown(
                "- The coolant loop runs for the **pre-chill duration**, then the umbilical "
                "releases and the avionics coast on stored cold (and PCM) through the hold and ascent.\n"
                "- **Fail (too warm):** electronics pass the upper limit.\n"
                "- **Fail (too cold):** the cold plate drops below the dew point while on the "
                "ground, the water coolant drops below 0 C, or the electronics drop below "
                "their lower limit.\n"
                "- **Score (0 to 100):** up to 50 for keeping about 5 K of margin on both sides, "
                "30 for using less PCM mass, 20 for using less chiller electricity.\n"
                "- Every launch is saved in the flight log below, so you can use it for your "
                "parameter-sweep investigations.")

    if launched:
        items = tuple(sorted(player.items()))
        with st.spinner("Simulating the mission..."):
            res, keep, series, p = run_mission(level, items)
        st.session_state["game_run"] = dict(level=level, items=items)
        log = st.session_state.setdefault("flight_log", [])
        log.append({"Attempt": len(log) + 1, "Mission": level, "Result": res["title"],
                    "Score": res["score"],
                    **{PLAYER_VARS[k][0]: round(v / PLAYER_VARS[k][4], 3) for k, v in player.items()},
                    "Peak electronics [C]": round(res["Te_peak"], 2),
                    "Min cold plate on ground [C]": round(res["Tc_ground_min"], 2),
                    "Max PCM melted [%]": round(100 * res["melt_max"], 1),
                    "Chiller energy [Wh]": round(1000 * res["E_chill_kWh"], 1)})

    run = st.session_state.get("game_run")
    active = run is not None and run["level"] == level
    with right:
        if active:
            res, keep, series, p = run_mission(run["level"], run["items"])
            html = build_html("game_scene.html", scene_data(level, p, "run", res, series))
        else:
            html = build_html("game_scene.html", scene_data(level, base_p, "idle"))
        show(html, 640)

    if not active:
        return

    st.divider()
    if res["success"]:
        st.success(f"**{res['title']}** · score {res['score']} / 100 · {'★' * res['stars']}{'☆' * (3 - res['stars'])}  \n"
                   f"{res['message']}")
    else:
        st.error(f"**{res['title']}**  \n{res['message']}")
    st.caption(f"Hint: {res['hint']}")

    c = st.columns(5)
    c[0].metric("Peak electronics", f"{res['Te_peak']:.1f} C", f"{res['hot_margin']:+.1f} K margin",
                delta_color="normal" if res["hot_margin"] >= 0 else "inverse")
    c[1].metric("Electronics at liftoff", f"{res['Te_lift']:.1f} C")
    c[2].metric("Coldest cold plate (ground)", f"{res['Tc_ground_min']:.1f} C",
                f"{res['Tc_ground_min'] - p['dew']:+.1f} K vs dew point",
                delta_color="normal" if res["Tc_ground_min"] >= p["dew"] else "inverse")
    c[3].metric("Max PCM melted", f"{100 * res['melt_max']:.0f} %")
    c[4].metric("Chiller electricity", f"{1000 * res['E_chill_kWh']:.0f} Wh")
    if res["success"]:
        b = res["score_breakdown"]
        st.caption(f"Score breakdown: safety margins {b['safety']} / 50, PCM mass {b['mass']} / 30, "
                   f"chiller energy {b['energy']} / 20. Energy balance error {res['err_pct']:.1e} %.")

    st.plotly_chart(results_chart(keep, p, res), width="stretch")

    log = st.session_state.get("flight_log", [])
    if log:
        st.subheader("Flight log")
        df = pd.DataFrame(log)
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("Download flight log (CSV)", df.to_csv(index=False).encode(),
                           "flight_log.csv", "text/csv")
