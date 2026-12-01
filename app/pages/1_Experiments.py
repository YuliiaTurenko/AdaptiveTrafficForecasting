"""Experiments explorer: filter by blockage length, method and seed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from dash_lib import analysis, data, plots
from dash_lib.config import DURATIONS, HORIZON_LABELS, MAPE_FLOOR, NORMAL_LIMIT, label, sort_variants
from dash_lib.ui import missing_file, setup_page, show_chart, show_table

setup_page("Experiments")
st.title("Experiments")
st.caption("Compare methods on the test split. Disrupted = incident window on the affected sensors "
           "plus a recovery tail; normal = everything else.")

metrics = data.load_metrics()
if metrics is None:
    missing_file("metrics.csv")
try:
    analysis.check_metrics(metrics)
except ValueError as e:
    st.error(str(e))
    st.stop()

# ---------------------------------------------------------------- sidebar filters
all_variants = sort_variants(metrics["variant"].unique())
all_seeds = sorted(int(s) for s in metrics["seed"].unique())
durs = [d for d in DURATIONS if d in set(metrics["dur"])] or sorted(metrics["dur"].unique())

st.sidebar.header("Filters")
dur = st.sidebar.radio("Blockage length", durs, format_func=lambda d: DURATIONS.get(d, f"{d} steps"))
variants = st.sidebar.multiselect("Methods", all_variants,
                                  default=[v for v in all_variants if v != "naive"], format_func=label)
seeds = st.sidebar.multiselect("Seeds", all_seeds, default=all_seeds)
st.sidebar.caption("Naive fine-tuning is off by default: it is about 2-3 mph worse and flattens "
                   "every chart. Add it above to see it.")

if not variants or not seeds:
    st.info("Select at least one method and one seed in the sidebar.")
    st.stop()
variants = sort_variants(variants)

m = metrics[metrics["seed"].isin(seeds)]
gains = analysis.variant_gains(m)
summary = analysis.summarize_gains(gains)
summary_dur = summary[summary["dur"] == dur]
tbl = analysis.mae_summary(metrics, dur, variants, seeds)
hg = analysis.gain_by_horizon(metrics, dur, seeds)
if len(seeds) == 1:
    st.caption("Only one seed selected, so there are no error bars.")

tab1, tab2, tab3 = st.tabs(["MAE by horizon", "Gain vs static", "Table"])

with tab1:
    st.subheader(f"MAE by forecast horizon · {DURATIONS.get(dur, dur)}")
    show_chart(plots.mae_bars(tbl, variants))
    st.caption("Lower is better. Bars are the mean over the selected seeds, whiskers one std.")

with tab2:
    st.subheader(f"Gain vs the static model · {DURATIONS.get(dur, dur)}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Disrupted period** (avg of 15/30/60 min)")
        show_chart(plots.variant_bars(summary_dur, variants, "gain_mean", "gain_std",
                                      "Gain (mph, higher is better)"), key="gain")
    with right:
        st.markdown("**Normal period**, 15-min MAE change")
        show_chart(plots.variant_bars(summary_dur, variants, "delta_mean", "delta_std",
                                      "Change in MAE (mph, lower is better)", limit=NORMAL_LIMIT,
                                      limit_label=f"limit +{NORMAL_LIMIT}", fmt="+.4f"), key="delta")
    st.markdown("**Gain by horizon, disrupted period**")
    show_chart(plots.horizon_gain_bars(hg, variants), key="hgain")
    st.caption("The 60-min forecast is left untouched by the node adapter and the rule by design, so "
               "their gain there is zero.")

with tab3:
    st.subheader("All numbers")
    periods = st.multiselect("Period", ["normal", "disrupted", "all"], default=["normal", "disrupted"])
    t = tbl[tbl["period"].isin(periods)].copy()
    t.insert(0, "Method", t["variant"].map(label))
    t["horizon"] = t["horizon"].map(lambda h: HORIZON_LABELS.get(h, h))
    t = t.rename(columns={"period": "Period", "horizon": "Horizon", "mae_mean": "MAE", "mae_std": "MAE std",
                          "rmse_mean": "RMSE", "mape_mean": "MAPE %", "n_seeds": "Seeds"})
    t = t.drop(columns="variant")
    show_table(t, hide_index=True, column_config={
        "MAE": st.column_config.NumberColumn(format="%.3f"),
        "MAE std": st.column_config.NumberColumn(format="%.3f"),
        "RMSE": st.column_config.NumberColumn(format="%.3f"),
        "MAPE %": st.column_config.NumberColumn(format="%.1f"),
    })
    st.download_button("Download table as CSV", t.to_csv(index=False).encode("utf-8"),
                       file_name=f"experiments_dur{dur}.csv", mime="text/csv")
    st.caption(f"MAPE uses a {MAPE_FLOOR:.0f} mph floor and is ~100 % in disrupted periods for every "
               "method, because blocked speeds are near that floor. Use MAE for conclusions.")
