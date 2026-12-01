"""Synthetic incidents: how they are built, the catalogue, and example forecasts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from dash_lib import analysis, data
from dash_lib.config import DURATIONS, RESULTS
from dash_lib.ui import setup_page, show_image, show_table

setup_page("Incidents")
st.title("Incidents")
st.markdown(
    "Disruptions are injected into the METR-LA series before the replay: **5 graph-adjacent sensors** "
    "drop to **0.15×** their speed (with a short ramp), and the change appears both in the model's "
    "inputs and in the targets. The same schedule is used for every method."
)

tab1, tab2 = st.tabs(["Example forecasts", "Incident catalogue"])

with tab1:
    st.caption("Forecasts are plotted at their target time. Shaded = blockage, dotted = alarms. "
               "The first two are best cases picked to show the mechanism; the third is a typical "
               "case. The averages are on the Experiments page.")
    examples = [
        ("fig_incident_seed0_dur9_6.png", "45-min blockage, seed 0, incident 6 · a best case"),
        ("fig_incident_seed0_dur24_5.png", "2-hour blockage, seed 0, incident 5 · a best case"),
        ("fig_incident_seed0_dur24_9.png", "2-hour blockage, seed 0, incident 9 · a typical case (median gain of the rule)"),
    ]
    found = False
    for fname, cap in examples:
        p = RESULTS / fname
        if p.exists():
            found = True
            show_image(p, cap)
    if not found:
        st.warning("No `fig_incident_*.png` files in `results/`.")

with tab2:
    inc = data.load_incidents()
    if inc is None:
        st.warning("No `results/incidents_seed*_dur*.csv` files found.")
    else:
        seeds = sorted(int(s) for s in inc["seed"].unique())
        durs = [d for d in DURATIONS if d in set(inc["dur"])] or sorted(inc["dur"].unique())
        c1, c2 = st.columns(2)
        seed = c1.selectbox("Seed", seeds)
        dur = c2.selectbox("Blockage length", durs, format_func=lambda d: DURATIONS.get(d, f"{d} steps"))
        cur = analysis.incident_table(inc[(inc["seed"] == seed) & (inc["dur"] == dur)]).reset_index(drop=True)
        k1, k2, k3 = st.columns(3)
        k1.metric("Incidents", len(cur))
        k2.metric("Length", f"{int(cur['minutes'].iloc[0])} min" if len(cur) else "–")
        k3.metric("Speed factor", f"{cur['factor'].iloc[0]:.2f}×" if len(cur) else "–")
        show_table(pd.DataFrame({
            "#": cur.index, "Window start": cur["onset_time"], "Window end": cur["end_time"],
            "Blockage (min)": cur["minutes"], "Sensors (index)": cur["sensors"]}), hide_index=True)
        st.caption("Times are derived from the step index (5-minute steps from 2012-03-01 00:00). "
                   "The window is the interval used for scoring and runs a few steps longer than the "
                   "blockage itself. The incident number matches the figure file names.")
