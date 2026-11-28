"""Drift detection: behaviour in the test replay and the validation calibration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from dash_lib import analysis, data, plots
from dash_lib.config import DURATIONS, KIND_LABELS, STEP_MINUTES, label, sort_variants
from dash_lib.ui import setup_page, show_chart, show_table

setup_page("Detector")
st.title("Drift detection")
st.markdown(
    "The detector watches the model's own one-step forecast errors. Each sensor's error is z-scored "
    "against its usual error at that time of day, confirmed by graph neighbours, and fed to a "
    "river change detector. An alarm starts the online update. One step is "
    f"{STEP_MINUTES} minutes."
)

det = data.load_csv("detection.csv")
cal_raw = data.load_csv("calibration.csv")
chosen = data.load_json("detector.json")
e0 = data.load_json("detector_E0.json")

tab1, tab2 = st.tabs(["In the replay (test)", "Calibration (validation)"])

with tab1:
    if det is None:
        st.warning("`results/detection.csv` not found.")
    else:
        durs = [d for d in DURATIONS if d in set(det["dur"])] or sorted(det["dur"].unique())
        dur = st.radio("Blockage length", durs, horizontal=True,
                       format_func=lambda d: DURATIONS.get(d, f"{d} steps"))
        s = analysis.detection_summary(det, dur)
        variants = sort_variants(s["variant"])
        s = s.set_index("variant").loc[variants].reset_index()

        tbl = pd.DataFrame({
            "Method": s["variant"].map(label),
            "Events / seed": s["events_ps"], "Detected / seed": s["detected_ps"],
            "Detected (%)": s["rate"] * 100, "Mean delay (steps)": s["delay"],
            "False alarms / day": s["false_per_day"], "Recovery (steps)": s["mean_ttr"],
            "Updates / seed": s["updates_ps"], "Update time (ms)": s["update_ms"]})
        show_table(tbl, hide_index=True, column_config={
            c: st.column_config.NumberColumn(format=f) for c, f in {
                "Events / seed": "%.1f", "Detected / seed": "%.1f", "Detected (%)": "%.0f",
                "Mean delay (steps)": "%.1f", "False alarms / day": "%.2f", "Recovery (steps)": "%.1f",
                "Updates / seed": "%.0f", "Update time (ms)": "%.0f"}.items()})
        st.caption("Pooled over seeds; delay is weighted by detections. Delay = alarm step minus "
                   "onset step. A false alarm is an alarm outside every incident window. Methods use "
                   "different detector thresholds (the tuned finalists use lower ones), so rows are "
                   "not directly comparable.")

        a, b = st.columns(2)
        s = s.assign(_nan=float("nan"))
        with a:
            st.markdown("**Incidents detected (%)**")
            s["pct"] = s["rate"] * 100
            show_chart(plots.variant_bars(s, variants, "pct", "_nan", "Detected (%)", fmt=".0f", unit=" %"),
                       key="rate")
        with b:
            st.markdown("**False alarms per day**")
            show_chart(plots.variant_bars(s, variants, "false_per_day", "_nan", "False alarms / day",
                                          fmt=".2f", unit=" / day"), key="fpd")

with tab2:
    if cal_raw is None:
        st.warning("`results/calibration.csv` not found.")
    else:
        cal = analysis.calibration_frame(cal_raw)
        if chosen:
            kind = KIND_LABELS.get(chosen.get("kind"), chosen.get("kind"))
            sig = analysis.signal_label(chosen.get("norm"), chosen.get("agg"))
            st.markdown(f"**Calibrated detector:** {kind} (threshold {chosen.get('threshold')}, "
                        f"δ {chosen.get('delta')}) on the {sig}.")
            c = st.columns(3)
            c[0].metric("Incidents detected", f"{chosen['val_rate']:.0%}")
            c[1].metric("Mean delay", f"{chosen['val_delay']:.1f} steps")
            c[2].metric("False alarms / day", f"{chosen['val_false_per_day']:.2f}")
            if e0:
                st.caption(f"The earlier choice scored {e0['val_rate']:.0%} detected, "
                           f"{e0['val_delay']:.1f} steps delay, {e0['val_false_per_day']:.2f} false alarms/day. "
                           "The tuned methods later lowered the threshold end to end (docs/EXPERIMENTS.md E10 to E15).")

        st.markdown("**Every configuration tried** (validation incidents, grid over signal and detector)")
        color_by = st.selectbox("Colour by", ["kind_label", "signal", "agg"],
                                format_func=lambda k: {"kind_label": "Detector", "signal": "Signal",
                                                       "agg": "Aggregation"}[k])
        marks = []
        if chosen:
            marks.append(("Calibrated choice", analysis.find_config(cal, chosen), "#e34948"))
        if e0:
            marks.append(("Earlier choice", analysis.find_config(cal, e0), "#ffffff"))
        show_chart(plots.calibration_scatter(cal, color_by, marks))
        st.caption("Top-left is best: many incidents caught with few false alarms. Stars mark the chosen settings.")

        limit = st.slider("Best configurations with at most this many false alarms per day", 0.0, 5.0, 1.0, 0.1)
        top = analysis.best_under_false_alarms(cal, limit)
        if top.empty:
            st.info("No configuration meets that limit.")
        else:
            show_table(pd.DataFrame({
                "Detector": top["kind_label"], "Signal": top["signal"], "Parameters": top["params_text"],
                "Detected (%)": top["rate"] * 100, "Delay (steps)": top["mean_delay"],
                "False alarms / day": top["false_per_day"]}), hide_index=True, column_config={
                "Detected (%)": st.column_config.NumberColumn(format="%.0f"),
                "Delay (steps)": st.column_config.NumberColumn(format="%.1f"),
                "False alarms / day": st.column_config.NumberColumn(format="%.2f")})
