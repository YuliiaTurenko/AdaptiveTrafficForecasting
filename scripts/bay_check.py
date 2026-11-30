"""Does the METR-LA result transfer to PEMS-BAY? Static vs EWMA vs the node adapter, no tuning on BAY.

Every setting (detector, node-global and ewma parameters) is copied from METR-LA, where it was chosen on
validation. On BAY only the per-sensor error profile (training period) and the normal band (validation)
are recomputed, as the METR pipeline does. Same synthetic blockages (5 adjacent sensors, 45 min / 2 h,
one per day, seeds 0-2), then the same per-incident paired bootstrap as scripts/incident_ci.py.

PEMS-BAY has one gap: 2017-03-12 02:00-02:55 (DST) is missing, so after it the row index lags wall
clock by 12 steps. drift.DetectOnly uses now % 288 as the time-of-day slot, so the profile is built by
wall-clock slot and then rolled by the number of missing steps before validation (12 on BAY, 0 if the
series has no gap); validation and test are both after the gap, so this is exact there.

The same script tests other checkpoints, e.g. the extra METR-LA training seeds:

  python scripts/bay_check.py                                    # PEMS-BAY, results/bay/
  python scripts/bay_check.py --dataset metr --ckpt checkpoints/metr_s1_exp1_best_2.73.pth --out results/seeds/s1
"""
import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import adapt  # noqa: E402
import data  # noqa: E402
import drift  # noqa: E402
import gwn  # noqa: E402
import incidents  # noqa: E402
import metrics  # noqa: E402
import replay  # noqa: E402
from incident_ci import boot_ci, per_incident_mae  # noqa: E402
from run_experiments import DEV, period_masks  # noqa: E402

BAY = ROOT / "data_bay"
OUT = ROOT / "results" / "bay"  # set from --out in main()
DATASETS = {  # speed df, scaler dir, adjacency pickle, nodes
    "bay": (lambda: pd.read_hdf(BAY / "pems-bay-pd3.h5"), BAY / "PEMS-BAY", BAY / "sensor_graph" / "adj_mx_bay.pkl", 325),
    "metr": (lambda: data.load_speed_df(), data.DATA / "METR-LA", data.ADJ_PKL, 207),
}
ADJ, NODES = None, None
VARIANTS = {k: v for k, v in ((json.loads(l)["name"], json.loads(l)) for f in ("test_variants.jsonl", "test_variants_ewma.jsonl")
            for l in (ROOT / "results" / f).read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")) if k in ("static", "ewma", "node-global")}


def build(ckpt):
    return gwn.build(DEV, ckpt, adj_pkl=ADJ, nodes=NODES)


def setup(ckpt, speed, tod, scaler, adj, shift):
    """Detector config as in run_experiments.detector_config, with BAY's error profile and band."""
    f = OUT / "profile.npz"
    n_train, n_val, _ = data.split_bounds(len(speed))
    if not f.exists():
        t0, t1 = replay.SEQ - 1, replay.SEQ - 1 + n_train - 1
        p = replay.replay(build(ckpt), speed, tod, scaler, t0, t1, device=DEV)["preds"][:, 0]
        y = speed[t0 + 1: t1 + 2]
        err = np.where(y != 0, np.abs(p - y), np.nan)
        slot = np.rint(tod[t0 + 1: t1 + 2] * 288).astype(int) % 288  # wall clock
        mu = np.full((288, speed.shape[1]), np.nan)
        sd = mu.copy()
        with np.errstate(all="ignore"):
            for k in range(288):
                mu[k], sd[k] = np.nanmean(err[slot == k], 0), np.nanstd(err[slot == k], 0)
        mu = np.where(np.isnan(mu), np.nanmean(err, 0), mu)
        sd = np.maximum(np.where(np.isnan(sd), np.nanstd(err, 0), sd), 0.5)
        mu, sd = np.roll(mu, -shift, 0), np.roll(sd, -shift, 0)  # index slot s = wall slot s + shift
        np.savez(f, mu=mu, sd=sd)
    z = np.load(f)
    c = json.loads((ROOT / "results" / "detector.json").read_text())
    det = {k: v for k, v in c.items() if k not in ("norm", "ckpt") and not k.startswith("val_")}
    det["norm"] = (z["mu"], z["sd"])
    det["nbrs"] = drift.neighbour_index(adj)

    fb = OUT / "band.json"
    if not fb.exists():
        v0 = replay.SEQ - 1 + n_train
        v1 = v0 + n_val - 1 - replay.SEQ
        p = replay.replay(build(ckpt), speed, tod, scaler, v0, v1, device=DEV)["preds"][:, 0]
        y = speed[v0 + 1: v1 + 2]
        err = np.where(y != 0, np.abs(p - y), np.nan)
        sig = drift.aggregate(err, det["agg"], det["norm"], np.arange(v0 + 1, v1 + 2) % 288, det["nbrs"])
        fb.write_text(json.dumps(dict(det=(float(np.nanmean(sig)), float(np.nanstd(sig))))))
    return det, json.loads(fb.read_text())


def main():
    global OUT, ADJ, NODES
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, default="bay")
    ap.add_argument("--ckpt", default=None, help="default: the newest <dataset>_exp1_best_*.pth")
    ap.add_argument("--out", default=None, help="default: results/bay for bay, required otherwise")
    a = ap.parse_args()
    load_df, scaler_dir, ADJ, NODES = DATASETS[a.dataset]
    OUT = ROOT / (a.out or ("results/bay" if a.dataset == "bay" else ap.error("--out is required")))
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = Path(a.ckpt) if a.ckpt else sorted((ROOT / "checkpoints").glob(f"{a.dataset}_exp1_best_*.pth"))[-1]
    df = load_df()
    speed, tod = df.values.astype(np.float32), replay.time_of_day(df.index)
    scaler = data.official_scaler(scaler_dir)
    _, adj = data.load_adj(ADJ)
    t0, t_end = data.test_start(len(speed)), len(speed) - 1 - replay.SEQ
    n_train, _, _ = data.split_bounds(len(speed))
    v0 = replay.SEQ - 1 + n_train
    shift = int((df.index[v0] - df.index[0]) / pd.Timedelta("5min")) - v0  # steps missing before validation
    det0, band = setup(ckpt, speed, tod, scaler, adj, shift)
    print(f"{ckpt.name}; test steps {t_end - t0 + 1}; slot shift {shift}; band {band['det']}", flush=True)

    rows = []
    for dur in (9, 24):
        for seed in (0, 1, 2):
            ev = incidents.schedule(adj, speed, t0, t_end, seed=seed, ramp=2, duration=dur)
            series = incidents.inject(speed, ev)
            y = replay.targets(series, t0, t_end - t0 + 1)
            normal, disrupted = period_masks(ev, t0, t_end - t0 + 1, speed.shape[1])
            for name, cfg in VARIANTS.items():
                f = OUT / f"seed{seed}_dur{dur}_{name}.npz"
                if not f.exists():
                    cfg = {k: v for k, v in cfg.items() if k != "name"}
                    kind = cfg.pop("policy")
                    det = {**det0, **cfg.pop("det", {})}
                    torch.manual_seed(seed)
                    model = build(ckpt)
                    pol = adapt.POLICIES[kind](model, tod, scaler, DEV, band=(*band["det"], 1.0), **det, **cfg)
                    p = replay.replay(model, series, tod, scaler, t0, t_end, pol, DEV)["preds"]
                    m = {f"{per}_{h}": metrics.masked_metrics(p[:, i], y[:, i], extra_mask=mk[:, i])["mae"]
                         for per, mk in [("normal", normal), ("disrupted", disrupted)]
                         for h, i in metrics.HORIZONS.items()}
                    np.savez_compressed(f, preds=p[:, [0, 2, 5, 11]], mae=json.dumps(m),
                                        n_alarms=len(getattr(pol, "alarms", [])))
                    print(f"dur {dur} seed {seed} {name:12s} {m}", flush=True)
                rows.append(dict(dur=dur, seed=seed, variant=name, **json.loads(str(np.load(f)["mae"]))))
            ev.to_csv(OUT / f"incidents_seed{seed}_dur{dur}.csv", index=False)

    mae = pd.DataFrame(rows).groupby(["dur", "variant"]).mean(numeric_only=True).drop(columns="seed")
    mae.to_csv(OUT / "mae.csv", float_format="%.4f")
    print(mae.round(3).to_string())

    ci = []
    for dur in (9, 24):
        d = {"ewma": [], "node-global": [], "node-global - ewma": []}
        for seed in (0, 1, 2):
            ev = pd.read_csv(OUT / f"incidents_seed{seed}_dur{dur}.csv")
            ev["sensors"] = ev["sensors"].apply(ast.literal_eval)
            y = replay.targets(incidents.inject(speed, ev), t0, t_end - t0 + 1)
            e = {v: per_incident_mae(np.load(OUT / f"seed{seed}_dur{dur}_{v}.npz")["preds"], y, ev, t0)
                 for v in VARIANTS}
            d["ewma"].append(e["static"] - e["ewma"])
            d["node-global"].append(e["static"] - e["node-global"])
            d["node-global - ewma"].append(e["ewma"] - e["node-global"])  # positive = adapter better
        for k, v in d.items():
            v = np.concatenate(v)
            v = v[~np.isnan(v)]
            mean, lo, hi = boot_ci(v)
            ci.append(dict(dur=dur, comparison=k, n=len(v), gain=mean, lo=lo, hi=hi, frac_better=(v > 0).mean()))
            print(f"dur {dur:2d} {k:20s} n={len(v)} {mean:+.3f} [{lo:+.3f}, {hi:+.3f}] better in {100 * (v > 0).mean():.0f}%")
    pd.DataFrame(ci).to_csv(OUT / "incident_ci.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
