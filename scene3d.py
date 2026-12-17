"""Helpers that turn model results into the 3D scenes (three.js inside an iframe).

The HTML templates (game_scene.html, diagram_scene.html) hold all the 3D code.
Python only fills in a JSON blob, so the physics stays in the model files.
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def _clean(obj):
    """Make numpy values and NaN JSON-safe."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def build_html(template_name, data):
    html = (HERE / template_name).read_text(encoding="utf-8")
    blob = json.dumps(_clean(data)).replace("</", "<\\/")
    return html.replace("__DATA__", blob)


def diagram_series(r, n=240):
    """Downsample a full-system run for the 3D diagram's time scrubber."""
    p = r["p"]
    t = r["t"]
    t_cut = p["t_pad"]
    t_lift = t_cut + p["t_gap"]
    t_end = t_lift + p["t_ascent"]
    # spend half the samples on gap + ascent so the interesting part scrubs smoothly
    n_pad = n // 2
    ts = np.concatenate([np.linspace(0, t_cut, n_pad, endpoint=False),
                         np.linspace(t_cut + 1.0, t_end, n - n_pad)])
    keys = ["Te", "Tc", "Tr", "Tw", "Tp", "melt", "T1", "T2", "T3", "P", "mdot", "W_pump",
            "Q_ch", "W_ch", "Q_cp", "eps_cp", "Q_ec", "Q_pcm", "Q_cw", "Q_wa", "Q_ra", "Q_aero", "dP"]
    out = {"t": ts}
    for k in keys:
        out[k] = np.round(np.interp(ts, t, np.nan_to_num(r[k], nan=-999.0)), 4)
    out["phase"] = ["pad" if x < t_cut else "gap" if x < t_lift else "ascent" for x in ts]
    return out


def show(html, height):
    """Embed a 3D scene. Uses st.iframe on new Streamlit, components.html on older versions."""
    import streamlit as st
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:  # Streamlit releases before st.iframe existed
        import streamlit.components.v1 as components
        components.html(html, height=height)
