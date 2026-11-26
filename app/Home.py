"""Overview page: what the project does, baseline check, headline results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from dash_lib import analysis, data, plots
from dash_lib.config import DURATIONS, MAPE_FLOOR, NORMAL_LIMIT, VARIANTS, label, sort_variants
from dash_lib.ui import missing_file, setup_page, show_chart, show_table

setup_page("Overview")

st.title("Adaptive traffic speed forecasting under sudden disruptions")
st.caption("Course project · Adaptive Data Processing (DE0297) · Riga Technical University")

st.markdown(
    "A Graph WaveNet forecaster trained on **METR-LA** (207 sensors, 5-minute steps) is run as if it "
    "were live, one step at a time. A drift detector watches the model's own forecast errors. When "
    "something like an accident throws the forecasts off, a small online update corrects them while "
    "the disruption is still going on, without retraining and without making normal periods worse."
)

c1, c2, c3 = st.columns(3)
with c1.container(border=True):
    st.markdown("**1 · Replay**")
    st.write("The test period is replayed step by step. A forecast is scored only when its target "
             "time arrives, so no method can see a label early.")
with c2.container(border=True):
    st.markdown("**2 · Detect**")
    st.write("Page-Hinkley (river) runs on per-sensor, time-of-day-normalised one-step errors, "
             "confirmed by neighbouring sensors on the road graph.")
with c3.container(border=True):
    st.markdown("**3 · Adjust**")
    st.write("After an alarm, a small online correction is applied on top of the frozen model "
             "(or, for the naive baseline, every weight is fine-tuned).")

# ---------------------------------------------------------------- baseline
st.header("Baseline check")
base = data.load_baseline()
if base is None:
    st.warning("`results/baseline_eval.csv` not found, baseline section skipped.")
else:
    cols = st.columns(len(base))
    for col, (_, r) in zip(cols, base.iterrows()):
        col.metric(f"Test MAE, {r['horizon'].replace('min', ' min')}", f"{r['mae']:.2f} mph",
                   delta=f"{r['mae'] - r['paper_mae']:+.2f} vs paper ({r['paper_mae']:.2f})",
                   delta_color="off")
    st.caption(f"The frozen baseline reproduces the Graph WaveNet paper (Wu et al., IJCAI 2019). "
               f"MAPE uses a {MAPE_FLOOR:.0f} mph denominator floor.")
    with st.expander("Full baseline table"):
        show_table(base.rename(columns={
            "horizon": "Horizon", "mae": "MAE", "rmse": "RMSE", "mape": "MAPE %",
            "paper_mae": "Paper MAE", "paper_rmse": "Paper RMSE", "paper_mape": "Paper MAPE %"}),
            hide_index=True)

# ---------------------------------------------------------------- headline results
st.header("Results on the test split")
metrics = data.load_metrics()
if metrics is None:
    missing_file("metrics.csv")

try:
    gains = analysis.variant_gains(metrics)
except ValueError as e:
    st.error(str(e))
    st.stop()
summary = analysis.summarize_gains(gains)
variants = sort_variants(summary["variant"].unique())
n_seeds = int(summary["n_seeds"].max())

st.markdown(
    f"Synthetic blockages of 5 adjacent sensors (speed scaled to 0.15×), {n_seeds} seeds, two lengths. "
    "**Gain** is static disrupted-period MAE minus the method's, averaged over 15/30/60 min "
    "(positive means better than static). **Normal Δ** is the change in 15-min MAE outside "
    f"incidents; the agreed limit is +{NORMAL_LIMIT} mph."
)

rows = []
for v in variants:
    row = {"Method": label(v)}
    for dur, short in ((9, "45 min"), (24, "2 h")):
        row[f"Gain, {short} (mph)"] = analysis.fmt_pm(
            analysis.lookup(summary, dur, v, "gain_mean"), analysis.lookup(summary, dur, v, "gain_std"))
    for dur, short in ((9, "45 min"), (24, "2 h")):
        row[f"Normal Δ, {short} (mph)"] = analysis.fmt_pm(
            analysis.lookup(summary, dur, v, "delta_mean"), analysis.lookup(summary, dur, v, "delta_std"), digits=4)
    if v == "static":
        row["Within limit"] = "reference"
    else:
        d = [analysis.lookup(summary, dur, v, "delta_mean") for dur in (9, 24)]
        d = [x for x in d if x is not None]
        row["Within limit"] = "yes" if d and max(d) <= NORMAL_LIMIT else "no"
    rows.append(row)
show_table(pd.DataFrame(rows), hide_index=True)
st.caption("Mean ± std over seeds. Gain and Normal Δ are computed per seed against the static model "
           "on the same replay.")

zoom = st.checkbox("Zoom in on the adaptation methods (hide naive fine-tuning)", value=True)
shown = [v for v in variants if not (zoom and v == "naive")]
show_chart(plots.gain_bars(summary, shown))
if zoom and "naive" in variants:
    g9, g24 = (analysis.lookup(summary, d, "naive", "gain_mean") for d in (9, 24))
    if g9 is not None and g24 is not None:
        st.caption(f"Naive fine-tuning is hidden to keep the scale readable: it is {abs(g9):.2f} mph "
                   f"worse on 45-min and {abs(g24):.2f} mph worse on 2-h blockages.")

# ---------------------------------------------------------------- takeaways
st.header("What to take away")
pts = []
naive9 = analysis.lookup(summary, 9, "naive", "gain_mean")
naive_d = analysis.lookup(summary, 9, "naive", "delta_mean")
if naive9 is not None and naive_d is not None:
    pts.append(f"**Fine-tuning every weight is harmful.** It is {abs(naive9):.2f} mph worse during "
               f"disruptions and {naive_d:.2f} mph worse in normal periods.")
a9, a24, ad = (analysis.lookup(summary, 9, "node-global", "gain_mean"),
               analysis.lookup(summary, 24, "node-global", "gain_mean"),
               analysis.lookup(summary, 9, "node-global", "delta_mean"))
if None not in (a9, a24, ad):
    pts.append(f"**The per-sensor node adapter (ours) gives a small, consistent gain** "
               f"({a9:+.2f} mph on 45-min and {a24:+.2f} on 2-h blockages) at almost no cost in "
               f"normal periods ({ad:+.4f} mph).")
r9, r24 = (analysis.lookup(summary, 9, "rule-severe", "gain_mean"),
           analysis.lookup(summary, 24, "rule-severe", "gain_mean"))
if None not in (r9, r24):
    pts.append(f"**The severe-slowdown rule is best on long blockages** ({r24:+.2f} mph on 2 h, "
               f"{r9:+.2f} on 45 min).")
h9 = analysis.lookup(summary, 9, "head", "gain_mean")
if h9 is not None:
    pts.append("**Gradient steps on the output head change almost nothing**, which is why the "
               "per-sensor adapter was introduced.")
for p in pts:
    st.markdown(f"- {p}")

with st.expander("Caveats the report has to state"):
    st.markdown(
        "- **Gains are small in absolute terms.** Most of the remaining error comes from forecasts "
        "issued *before* an incident starts or that cross the moment it clears; no online method "
        "can know about those.\n"
        "- **The incidents are synthetic.** On real deep slowdowns in METR-LA, the static Graph "
        "WaveNet already beats a \"the slowdown persists\" correction, so the rule's gains are "
        "specific to the synthetic scenario.\n"
        "- **Choice among finalists used test data.** Three node-adapter finalists were compared on "
        "the test split, after tuning on validation only.\n"
        f"- **MAPE is not meaningful in disrupted periods.** Blocked speeds sit near the "
        f"{MAPE_FLOOR:.0f} mph floor, so MAPE is huge for every method. Use MAE."
    )

with st.expander("What does each method do?"):
    for v in variants:
        st.markdown(f"**{label(v)}** · {VARIANTS.get(v, {}).get('about', '')}")

st.caption("Data: `results/*.csv`, produced by `scripts/run_experiments.py`. "
           "Use the sidebar to open the other pages.")
