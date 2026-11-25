"""Per-incident paired bootstrap for the test results (no GPU, reads saved replays).

The headline gains (e.g. node-global +0.19 mph on 45-minute incidents) are means over ~21 incidents
x 3 incident schedules. This script asks whether they are distinguishable from zero: for every
incident it computes the disrupted-period MAE (affected sensors, target time in [onset, end + TAIL],
averaged over 15/30/60 min) for the static model and each variant, then bootstraps the mean paired
difference over incidents. Reads results/replays/seed{s}_dur{d}_{variant}.npz written by
scripts/run_experiments.py (preds at steps 1, 3, 6, 12) and results/incidents_seed{s}_dur{d}.csv.

  python scripts/incident_ci.py   -> results/incident_ci.csv
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data  # noqa: E402
import incidents  # noqa: E402
import replay  # noqa: E402

TAIL = 12  # same as run_experiments.TAIL
COLS = {"15min": 1, "30min": 2, "60min": 3}  # columns of the saved preds
STEP = {"15min": 2, "30min": 5, "60min": 11}  # index into the 12 targets
VARIANTS = ["ewma", "naive", "head", "head-reset", "node-global", "node-safe", "node-strong", "rule-severe"]


def per_incident_mae(preds, y, events, t0):
    """(n_events,) disrupted MAE per incident, mean over the three horizons."""
    steps = len(preds)
    out = []
    for e in events.itertuples():
        sens = ast.literal_eval(e.sensors) if isinstance(e.sensors, str) else e.sensors
        maes = []
        for h, c in COLS.items():
            k = STEP[h]
            tt = t0 + np.arange(steps) + k + 1  # target time of row i at this horizon
            rows = np.where((tt >= e.onset) & (tt <= e.end + TAIL))[0]
            p, t = preds[rows][:, c][:, sens], y[rows][:, k][:, sens]
            m = t != 0
            maes.append(np.abs(p[m] - t[m]).mean() if m.any() else np.nan)
        out.append(np.nanmean(maes))
    return np.array(out)


def boot_ci(d, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    speed = data.load_speed_df().values
    t0 = data.test_start(len(speed))
    rows = []
    for dur in (9, 24):
        diffs = {v: [] for v in VARIANTS}
        for seed in (0, 1, 2):
            ev = pd.read_csv(ROOT / "results" / f"incidents_seed{seed}_dur{dur}.csv")
            ev["sensors"] = ev["sensors"].apply(ast.literal_eval)
            series = incidents.inject(speed, ev)
            rp = ROOT / "results" / "replays"
            base = np.load(rp / f"seed{seed}_dur{dur}_static.npz")["preds"]
            y = replay.targets(series, t0, len(base))
            mae_s = per_incident_mae(base, y, ev, t0)
            for v in VARIANTS:
                mae_v = per_incident_mae(np.load(rp / f"seed{seed}_dur{dur}_{v}.npz")["preds"], y, ev, t0)
                diffs[v].append(mae_s - mae_v)  # positive = variant better
        for v in VARIANTS:
            d = np.concatenate(diffs[v])
            d = d[~np.isnan(d)]
            mean, lo, hi = boot_ci(d)
            rows.append(dict(dur=dur, variant=v, n_incidents=len(d), gain=mean, ci_lo=lo, ci_hi=hi,
                             frac_incidents_improved=(d > 0).mean()))
            print(f"dur {dur:2d} {v:12s} n={len(d):3d} gain {mean:+.3f} mph  95% CI [{lo:+.3f}, {hi:+.3f}]"
                  f"  improved in {100 * (d > 0).mean():.0f}% of incidents")
    pd.DataFrame(rows).to_csv(ROOT / "results" / "incident_ci.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
