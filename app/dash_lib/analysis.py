"""Pure pandas calculations on results/metrics.csv (no Streamlit, easy to test).

Definitions follow docs/EXPERIMENTS.md:
  gain          = static disrupted-period MAE minus the method's, averaged over 15/30/60 min
                  (positive = better than static), computed per seed and then averaged.
  norm15_delta  = normal-period MAE at 15 min minus static's (limit +0.005 mph).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZONS, ORDER

REQUIRED = {"seed", "dur", "variant", "period", "horizon", "mae", "rmse", "mape"}
KEYS = ["seed", "dur", "variant"]


def check_metrics(df: pd.DataFrame) -> None:
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"metrics.csv is missing columns: {sorted(missing)}")


def _sorted(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    order = df["variant"].map(lambda v: ORDER.get(v, 99))
    return df.assign(_o=order).sort_values(cols + ["_o"]).drop(columns="_o").reset_index(drop=True)


def variant_gains(metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per (seed, dur, variant): dis_avg, nor15, gain vs static, norm15_delta."""
    check_metrics(metrics)
    m = metrics[metrics["period"].isin(["normal", "disrupted"])]
    dis = m[m["period"] == "disrupted"].groupby(KEYS)["mae"].mean().rename("dis_avg")
    nor = m[(m["period"] == "normal") & (m["horizon"] == "15min")].groupby(KEYS)["mae"].mean().rename("nor15")
    out = pd.concat([dis, nor], axis=1).reset_index()
    ref = (out[out["variant"] == "static"][["seed", "dur", "dis_avg", "nor15"]]
           .rename(columns={"dis_avg": "static_dis_avg", "nor15": "static_nor15"}))
    out = out.merge(ref, on=["seed", "dur"], how="left")
    out["gain"] = out["static_dis_avg"] - out["dis_avg"]
    out["norm15_delta"] = out["nor15"] - out["static_nor15"]
    return _sorted(out, ["dur", "seed"])


def summarize_gains(gains: pd.DataFrame, ddof: int = 1) -> pd.DataFrame:
    """Mean and std over seeds, one row per (dur, variant)."""
    def sd(s):
        return s.std(ddof=ddof)

    out = gains.groupby(["dur", "variant"]).agg(
        gain_mean=("gain", "mean"), gain_std=("gain", sd),
        delta_mean=("norm15_delta", "mean"), delta_std=("norm15_delta", sd),
        dis_avg=("dis_avg", "mean"), static_dis_avg=("static_dis_avg", "mean"),
        n_seeds=("seed", "nunique"),
    ).reset_index()
    return _sorted(out, ["dur"])


def mae_summary(metrics: pd.DataFrame, dur: int, variants, seeds=None, ddof: int = 1) -> pd.DataFrame:
    """MAE/RMSE/MAPE per (variant, period, horizon), mean and std over seeds."""
    m = metrics[(metrics["dur"] == dur) & metrics["variant"].isin(list(variants))]
    if seeds is not None:
        m = m[m["seed"].isin(list(seeds))]

    def sd(s):
        return s.std(ddof=ddof)

    out = m.groupby(["variant", "period", "horizon"]).agg(
        mae_mean=("mae", "mean"), mae_std=("mae", sd),
        rmse_mean=("rmse", "mean"), mape_mean=("mape", "mean"),
        n_seeds=("seed", "nunique"),
    ).reset_index()
    return _sorted(out, ["period", "horizon"])


def gain_by_horizon(metrics: pd.DataFrame, dur: int, seeds=None, ddof: int = 1) -> pd.DataFrame:
    """Disrupted-period gain vs static at each horizon (mean/std over seeds)."""
    m = metrics[(metrics["period"] == "disrupted") & (metrics["dur"] == dur)]
    if seeds is not None:
        m = m[m["seed"].isin(list(seeds))]
    piv = m.pivot_table(index=["seed", "horizon"], columns="variant", values="mae")
    if "static" not in piv.columns:
        return pd.DataFrame(columns=["variant", "horizon", "gain_mean", "gain_std"])
    gain = -(piv.sub(piv["static"], axis=0))
    long = gain.reset_index().melt(id_vars=["seed", "horizon"], var_name="variant", value_name="gain")
    out = long.groupby(["variant", "horizon"])["gain"].agg(
        gain_mean="mean", gain_std=lambda s: s.std(ddof=ddof)).reset_index()
    return _sorted(out, ["horizon"])


def fmt_pm(mean, std, digits: int = 3, signed: bool = True) -> str:
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "–"
    sign = "+" if signed else ""
    s = f"{mean:{sign}.{digits}f}"
    if std is not None and not (isinstance(std, float) and np.isnan(std)):
        s += f" ± {std:.{digits}f}"
    return s


def lookup(summary: pd.DataFrame, dur: int, variant: str, col: str):
    r = summary[(summary["dur"] == dur) & (summary["variant"] == variant)]
    return float(r[col].iloc[0]) if len(r) else None
