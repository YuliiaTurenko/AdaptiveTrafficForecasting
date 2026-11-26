"""Tests for app/dash_lib/analysis.py on a small synthetic metrics frame (no results/ needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from dash_lib import analysis  # noqa: E402

HOR = ["15min", "30min", "60min"]


def make_metrics():
    rows = []
    # (disrupted mae offset vs static, normal 15 min offset vs static)
    spec = {"static": (0.0, 0.0), "naive": (3.0, 1.8), "node-global": (-0.2, 0.004)}
    for seed in (0, 1, 2):
        for dur in (9, 24):
            for v, (d_off, n_off) in spec.items():
                for p in ("all", "normal", "disrupted"):
                    for h, base in zip(HOR, (13.0, 21.0, 25.0)):
                        if p == "disrupted":
                            mae = base + d_off + 0.01 * seed
                        elif p == "normal":
                            mae = 2.5 + (n_off if h == "15min" else 0.0) + 0.01 * seed
                        else:
                            mae = 3.0
                        rows.append(dict(seed=seed, dur=dur, variant=v, period=p, horizon=h,
                                         mae=mae, rmse=mae * 2, mape=mae * 3, n=1000))
    return pd.DataFrame(rows)


def test_variant_gains_sign_and_values():
    g = analysis.variant_gains(make_metrics())
    naive = g[(g.variant == "naive") & (g.dur == 9)]
    node = g[(g.variant == "node-global") & (g.dur == 9)]
    stat = g[(g.variant == "static") & (g.dur == 9)]
    assert np.allclose(naive.gain, -3.0)          # worse than static -> negative gain
    assert np.allclose(node.gain, 0.2)            # better -> positive gain
    assert np.allclose(naive.norm15_delta, 1.8)
    assert np.allclose(node.norm15_delta, 0.004)
    assert np.allclose(stat.gain, 0.0)


def test_summary_shape_and_std():
    g = analysis.variant_gains(make_metrics())
    s = analysis.summarize_gains(g)
    assert len(s) == 2 * 3                          # 2 durations x 3 variants
    assert (s.n_seeds == 3).all()
    r = s[(s.dur == 24) & (s.variant == "node-global")].iloc[0]
    assert np.isclose(r.gain_mean, 0.2) and np.isclose(r.gain_std, 0.0)


def test_mae_summary_and_horizon_gain():
    m = make_metrics()
    t = analysis.mae_summary(m, 9, ["static", "node-global"], seeds=[0, 1])
    assert set(t.period) == {"all", "normal", "disrupted"}
    assert (t.n_seeds == 2).all()
    hg = analysis.gain_by_horizon(m, 9)
    r = hg[(hg.variant == "node-global") & (hg.horizon == "30min")].iloc[0]
    assert np.isclose(r.gain_mean, 0.2)


def test_missing_static_does_not_crash():
    m = make_metrics()
    m = m[m.variant != "static"]
    g = analysis.variant_gains(m)
    assert g.gain.isna().all()
    assert analysis.gain_by_horizon(m, 9).empty


def test_fmt_pm():
    assert analysis.fmt_pm(0.185, 0.047) == "+0.185 ± 0.047"
    assert analysis.fmt_pm(float("nan"), None) == "–"
    assert analysis.fmt_pm(0.0036, 0.001, digits=4) == "+0.0036 ± 0.0010"
