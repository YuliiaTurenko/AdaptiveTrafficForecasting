"""Pool bay_check.py results from several training seeds into one confidence interval.

Every model is tested on the same synthetic incidents (the schedule depends on the incident seed, not
on the model), so each comparison is a (models x incidents) matrix of per-incident gains. The CI comes
from a two-level bootstrap: resample models, then incidents, so it covers training variance as well
as incident variance. With 3-5 models the model level is coarse; the per-model means are printed too.

  python scripts/seed_ci.py results/seeds/s0 results/seeds/s1 results/seeds/s2
"""
import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import data  # noqa: E402
import incidents  # noqa: E402
import replay  # noqa: E402
from bay_check import DATASETS  # noqa: E402
from incident_ci import per_incident_mae  # noqa: E402

PAIRS = {"ewma": ("static", "ewma"), "node-global": ("static", "node-global"),
         "node-global - ewma": ("ewma", "node-global")}  # gain = MAE(a) - MAE(b), positive = b better


def two_level_ci(D, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    S, N = D.shape
    m = np.array([np.nanmean(D[rng.integers(0, S, S)][:, rng.integers(0, N, N)]) for _ in range(n)])
    return np.nanmean(D), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--dataset", choices=DATASETS, default="metr")
    ap.add_argument("--out", default=None, help="csv; default results/seeds/<dataset>_pooled_ci.csv")
    a = ap.parse_args()
    speed = DATASETS[a.dataset][0]().values.astype(np.float32)
    t0, t_end = data.test_start(len(speed)), len(speed) - 1 - replay.SEQ
    rows = []
    for dur in (9, 24):
        D = {k: [] for k in PAIRS}
        for d in map(Path, a.dirs):
            per = {k: [] for k in PAIRS}
            for seed in (0, 1, 2):
                ev = pd.read_csv(d / f"incidents_seed{seed}_dur{dur}.csv")
                ev["sensors"] = ev["sensors"].apply(ast.literal_eval)
                y = replay.targets(incidents.inject(speed, ev), t0, t_end - t0 + 1)
                e = {v: per_incident_mae(np.load(d / f"seed{seed}_dur{dur}_{v}.npz")["preds"], y, ev, t0)
                     for v in ("static", "ewma", "node-global")}
                for k, (x, z) in PAIRS.items():
                    per[k].append(e[x] - e[z])
            for k in PAIRS:
                D[k].append(np.concatenate(per[k]))
        for k in PAIRS:
            M = np.array(D[k])
            M = M[:, ~np.isnan(M).any(0)]
            mean, lo, hi = two_level_ci(M)
            per_model = np.nanmean(M, 1)
            rows.append(dict(dur=dur, comparison=k, models=len(M), n=M.shape[1], gain=mean, lo=lo, hi=hi,
                             per_model=" ".join(f"{x:+.3f}" for x in per_model)))
            print(f"dur {dur:2d} {k:20s} {len(M)} models x {M.shape[1]} incidents {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                  f"  per model {rows[-1]['per_model']}", flush=True)
    out = Path(a.out) if a.out else ROOT / "results" / "seeds" / f"{a.dataset}_pooled_ci.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
