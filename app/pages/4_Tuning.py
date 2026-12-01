"""Tuning explorer: every configuration tried on the validation period."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from dash_lib import analysis, data, plots
from dash_lib.config import DURATIONS, NORMAL_LIMIT
from dash_lib.ui import missing_file, setup_page, show_chart, show_table

setup_page("Tuning")
st.title("Tuning")
st.caption("Each run is one configuration replayed on the validation period (synthetic incidents "
           "with their own seeds) and compared with the static model. The test split is not used "
           "here. Source: `results/tuning.csv`, narrative in `docs/EXPERIMENTS.md`.")

raw = data.load_csv("tuning.csv")
if raw is None:
    missing_file("tuning.csv")
t = analysis.tuning_frame(raw)

st.sidebar.header("Filters")
durs = sorted(t["dur"].unique())
sel = st.sidebar.multiselect("Blockage length", durs, default=durs,
                             format_func=lambda d: DURATIONS.get(d, f"{d} steps"))
only_ok = st.sidebar.checkbox("Only runs within the normal-period limit", value=False)
query = st.sidebar.text_input("Search run name or setup", "")

f = t[t["dur"].isin(sel)]
if only_ok:
    f = f[f["ok"]]
if query:
    q = query.lower()
    f = f[f["name"].str.lower().str.contains(q, regex=False) | f["setup"].str.lower().str.contains(q, regex=False)]
if f.empty:
    st.info("No runs match the filters.")
    st.stop()

tab1, tab2 = st.tabs(["Overview", "All runs"])

with tab1:
    st.markdown(f"Constraint: the normal-period 15-min MAE may grow by at most **{NORMAL_LIMIT} mph**. "
                "Runs over that limit are shown as crosses.")
    show_chart(plots.tuning_scatter(f, NORMAL_LIMIT), key="scatter")
    st.markdown("**Progress through the experiments**")
    best = analysis.best_by_stage(f)
    if best.empty:
        st.info("No run in the current selection meets the limit.")
    else:
        show_chart(plots.stage_progress(best), key="stage")
        st.caption("Best gain among runs that meet the limit, per experiment, in the order they were run. "
                   "Some experiments only ran for one blockage length.")

with tab2:
    show = f.assign(Blockage=f["dur"].map(lambda d: DURATIONS.get(d, d)),
                    Detected=f["detected"].round(1).astype(str) + " / " + f["n_events"].round(1).astype(str))
    show = show[["name", "Blockage", "setup", "dis_gain", "norm15_delta", "dis_avg", "static_dis_avg",
                 "Detected", "false_per_day", "update_ms", "ok"]]
    show = show.rename(columns={
        "name": "Run", "setup": "Setup", "dis_gain": "Gain (mph)", "norm15_delta": "Normal Δ (mph)",
        "dis_avg": "Disrupted MAE", "static_dis_avg": "Static disrupted MAE",
        "false_per_day": "False alarms / day", "update_ms": "Update (ms)", "ok": "Within limit"})
    show_table(show, hide_index=True, column_config={
        "Gain (mph)": st.column_config.NumberColumn(format="%+.3f"),
        "Normal Δ (mph)": st.column_config.NumberColumn(format="%+.4f"),
        "Disrupted MAE": st.column_config.NumberColumn(format="%.3f"),
        "Static disrupted MAE": st.column_config.NumberColumn(format="%.3f"),
        "False alarms / day": st.column_config.NumberColumn(format="%.2f"),
        "Update (ms)": st.column_config.NumberColumn(format="%.0f")})
    st.download_button("Download table as CSV", show.to_csv(index=False).encode("utf-8"),
                       file_name="tuning_runs.csv", mime="text/csv")
    st.caption("Gain = static disrupted MAE minus the run's, averaged over 15/30/60 min. "
               "Detected is the average per seed.")
