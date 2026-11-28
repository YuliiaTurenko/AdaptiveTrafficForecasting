"""Where the disrupted-period error comes from (diagnostic E1)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from dash_lib import data, plots
from dash_lib.config import HORIZON_LABELS, HORIZONS, WHEN_ORDER
from dash_lib.ui import missing_file, setup_page, show_chart, show_table

setup_page("Error sources")
st.title("Where the disrupted-period error comes from")
st.caption("Static model on the validation incidents, incident sensors inside each incident's own "
           "window. Source: `results/diag_error_split.csv` (docs/EXPERIMENTS.md, E1).")

df = data.load_csv("diag_error_split.csv")
if df is None:
    missing_file("diag_error_split.csv")

st.markdown(
    "Every forecast is issued at some moment: **before** the incident starts, **during** it, or "
    "**after** it clears. An online update that reacts to an alarm can only help forecasts issued "
    "after the alarm, so the split shows how much error is within reach at all."
)

left, right = st.columns(2)
with left:
    st.markdown("**Share of the total error**")
    show_chart(plots.error_share_bars(df), key="share")
with right:
    st.markdown("**MAE by when the forecast was issued**")
    show_chart(plots.error_mae_bars(df), key="mae")


def share(h, w):
    r = df[(df["horizon"] == h) & (df["when"] == w)]
    return float(r["share_of_error"].iloc[0]) if len(r) else None


b15, b60 = share("15min", WHEN_ORDER[0]), share("60min", WHEN_ORDER[0])
d15, d60 = share("15min", WHEN_ORDER[1]), share("60min", WHEN_ORDER[1])
if None not in (b15, b60, d15, d60):
    st.markdown(
        f"- Forecasts issued **before** the onset carry **{b15:.0%}** of the 15-min error and "
        f"**{b60:.0%}** of the 60-min error. No online method can know about the incident yet.\n"
        f"- Only forecasts issued **during** the incident are within reach of an update: "
        f"**{d15:.0%}** of the error at 15 min and **{d60:.0%}** at 60 min.\n"
        "- This bounds the achievable gain, which is why the gains on the other pages are small."
    )

with st.expander("Why the correction has to be early and short-lived"):
    st.markdown(
        "While a blockage holds, the static model forecasts a recovery that comes too soon (its "
        "forecast is too high). Once the release falls inside the forecast horizon, the sign flips "
        "and a \"the slowdown persists\" correction starts to hurt. A useful update therefore has "
        "to fire early, stay local, and fade out."
    )

t = df.copy()
t["horizon"] = t["horizon"].map(lambda h: HORIZON_LABELS.get(h, h))
t["share_of_error"] = t["share_of_error"] * 100
t = t.rename(columns={"horizon": "Horizon", "when": "Issued", "abs_err_sum": "Sum of abs. error",
                      "n": "Forecasts", "mae": "MAE (mph)", "share_of_error": "Share of error (%)"})
with st.expander("Table"):
    show_table(t, hide_index=True, column_config={
        "Sum of abs. error": st.column_config.NumberColumn(format="%.0f"),
        "MAE (mph)": st.column_config.NumberColumn(format="%.2f"),
        "Share of error (%)": st.column_config.NumberColumn(format="%.1f")})
