# Adaptive traffic speed forecasting under sudden disruptions

Course project, Adaptive Data Processing (DE0297), Riga Technical University.

A Graph WaveNet forecaster trained on METR-LA (and checked on PEMS-BAY) is run as if it were live, one 5-minute step at a
time. A drift detector watches its own forecast errors, and when something like an accident
throws the forecasts off, a small online update corrects them while the disruption is still
going on, without retraining and without making normal periods worse.

## Results (test split, 3 seeds)

The frozen baseline reproduces the paper: test MAE 2.70 / 3.10 / 3.53 mph at 15 / 30 / 60 min
(Wu et al. report 2.69 / 3.07 / 3.53).

Improvement in disrupted-period MAE over the static model, averaged over 15/30/60 min, on
synthetic blockages of 5 adjacent sensors:

| method | 45 min blockages | 2 h blockages | normal period, 15 min |
|---|---|---|---|
| naive fine-tuning of all weights | 3.37 mph worse | 2.20 mph worse | 1.85 mph worse |
| gradient steps on the output head | no change | no change | 0.03 mph worse |
| per-sensor output adapter (ours) | 0.19 mph better | 0.27 mph better | 0.004 mph worse |
| severe-slowdown rule | 0.11 mph better | 0.85 mph better | 0.004 mph worse |

Are these gains distinguishable from noise? Paired over incidents (65 at 45 min, 62 at 2 h, pooled
over the three schedules), 95% bootstrap CI of the gain, from `scripts/incident_ci.py`:

| method | 45 min blockages | 2 h blockages |
|---|---|---|
| per-sensor output adapter (ours) | +0.20 [+0.13, +0.27], better in 69% of incidents | +0.27 [+0.17, +0.41], better in 82% |
| gradient steps on the output head | +0.00 [-0.01, +0.02] | -0.00 [-0.06, +0.05] |
| severe-slowdown rule | +0.13 [+0.06, +0.22] | +0.86 [+0.58, +1.16] |
| EWMA residual correction (external baseline, 3 lines, no detector) | +0.13 [+0.12, +0.15], better in 98% | +0.27 [+0.23, +0.32], better in 100% |

**The adapter does not beat a trivial baseline.** A per-sensor exponentially weighted mean of the last
1-step errors, added to the forecast (`EWMAResidual` in `src/adapt.py`, tuned on validation under the same
normal-period constraint), matches it. Paired over incidents, adapter minus EWMA is +0.06 [-0.004, +0.13]
on 45-minute blockages and -0.005 [-0.10, +0.12] on 2 h blockages, and EWMA costs less on the normal period
(15 min MAE 2.664 vs 2.666, static 2.663). The learned, detector-triggered update buys nothing measurable
over simple bias correction here.

The CIs cover incident-to-incident variation for one trained checkpoint. They do not cover training
variance.

### Second dataset: PEMS-BAY

The same training script on PEMS-BAY gives test MAE 1.30 / 1.64 / 1.95 mph at 15 / 30 / 60 min
(Wu et al.: 1.30 / 1.63 / 1.95). With every detector and adapter setting copied from METR-LA and nothing
retuned (`scripts/bay_check.py`), 108 incidents per length:

| gain over static, mph, 95% CI | 45 min blockages | 2 h blockages |
|---|---|---|
| per-sensor output adapter (ours) | +0.028 [+0.014, +0.042] | +0.043 [+0.032, +0.054] |
| EWMA residual correction | +0.042 [+0.033, +0.050] | +0.073 [+0.064, +0.082] |
| adapter minus EWMA | -0.014 [-0.029, +0.000] | -0.030 [-0.042, -0.019] |

Here EWMA is ahead of the adapter on 2 h blockages and level with it on 45 min ones, at the same
normal-period cost (about 0.001 mph). Both gains are much smaller than on METR-LA.

Most of the remaining error comes from forecasts issued before an incident starts or that cross
the moment it clears, which no online method can know about. On real slowdowns in the data the
static model already beats a "the slowdown persists" correction, so the rule's gains are specific
to the synthetic incidents. Details: `docs/EXPERIMENTS.md`.

## Layout

```
src/        data loading, Graph WaveNet wrapper, streaming replay, drift detection,
            online update policies, incident injection and mining, metrics
scripts/    training, tuning on validation, test experiments, plots
docs/       PLAN.md (plan and decisions), EXPERIMENTS.md (every experiment), IDEAS.md
results/    CSVs and figures
third_party/Graph-WaveNet   the authors' code, as a submodule, unmodified
```

## Setup

The trained Graph WaveNet weights are included (`checkpoints/metr_exp1_best_2.74.pth`, 1.3 MB), so
retraining is optional.

```
git clone --recurse-submodules https://github.com/emircabalak/adaptive-traffic-forecasting
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r requirements.txt
```

Data: download `metr-la.h5` from the DCRNN Google Drive folder (linked in the Graph WaveNet
README) into `data/` (57 MB, not stored here), and `adj_mx.pkl` plus `distances_la_2012.csv` from the DCRNN repository
into `data/sensor_graph/`. Then:

```
python src/data.py
python -c "import sys; sys.path.insert(0,'src'); import data; data.convert_for_pandas3()"
python third_party/Graph-WaveNet/generate_training_data.py --output_dir=data/METR-LA --traffic_df_filename=data/metr-la-pd3.h5
python scripts/eval_baseline.py            # uses the trained checkpoint in checkpoints/
python scripts/train_resumable.py          # only to retrain: about 2 h on a laptop GPU, resumes after interruptions
python scripts/run_experiments.py          # all variants in results/test_variants.jsonl
python scripts/plots.py
```

PEMS-BAY: put `pems-bay.h5` and `adj_mx_bay.pkl` from the same sources under `data_bay/`, convert
with `data.convert_for_pandas3(src, dst, group="speed")`, generate the windows into `data_bay/PEMS-BAY`,
then `python scripts/bay_check.py` (the trained weights are in `checkpoints/bay_exp1_best_1.59.pth`).

The `scripts/start_*.ps1` files start the long jobs in the background on Windows; each one can
be run again after a shutdown and continues where it stopped.

## References

- Wu et al., Graph WaveNet for Deep Spatial-Temporal Graph Modeling, IJCAI 2019.
- Li et al., Diffusion Convolutional Recurrent Neural Network, ICLR 2018 (METR-LA dataset).
- river (online machine learning in Python) for ADWIN and Page-Hinkley.
