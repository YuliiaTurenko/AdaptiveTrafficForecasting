# Adaptive traffic speed forecasting under sudden disruptions

Course project, Adaptive Data Processing (DE0297), Riga Technical University.

A Graph WaveNet forecaster trained on METR-LA (and checked on PEMS-BAY) is run as if it were
live, one 5-minute step at a time. A drift detector watches the model's own forecast errors, and
when something like an accident throws the forecasts off, a small online update tries to correct
them while the disruption is still going on, without retraining and without making normal
periods worse.

The project is mainly a careful measurement of how much such online updates help. Every label
is released only once its target time has passed, every method is compared on identical replays,
and gains come with confidence intervals over incidents and over training seeds. The short
answer: a learned, detector-triggered update helps, but a three-line bias correction (EWMA) gets
most of the way there. The learned update is ahead only on short METR-LA blockages, by less than
0.1 mph, and on PEMS-BAY EWMA is ahead.

## Results (test split)

The frozen baseline reproduces the paper: test MAE 2.70 / 3.10 / 3.53 mph at 15 / 30 / 60 min
(Wu et al. report 2.69 / 3.07 / 3.53). Over five training seeds the mean is 2.70 / 3.08 / 3.53
(standard deviation 0.015 / 0.026 / 0.039).

Improvement in disrupted-period MAE over the static model, averaged over 15/30/60 min, on
synthetic blockages of 5 adjacent sensors:

| method | 45 min blockages | 2 h blockages | normal period, 15 min |
|---|---|---|---|
| naive fine-tuning of all weights | 3.37 mph worse | 2.20 mph worse | 1.85 mph worse |
| gradient steps on the output head | no change | no change | 0.03 mph worse |
| per-sensor output adapter (ours) | 0.19 mph better | 0.27 mph better | 0.004 mph worse |
| severe-slowdown rule | 0.11 mph better | 0.85 mph better | 0.004 mph worse |

Most of the remaining error comes from forecasts issued before a blockage starts, or that cross
the moment it clears, and no online method can know either. The severe-slowdown rule (hold the last
observed speed on sensors far below their usual speed) looks strong on 2 h blockages, but that
gain belongs to the synthetic scenario: on real deep slowdowns in the data, Graph WaveNet's own
forecast already beats holding the last speed, at every duration (`docs/EXPERIMENTS.md`, E23b).

Are these gains distinguishable from noise? Paired over incidents (65 at 45 min, 62 at 2 h, pooled
over three incident schedules), 95% bootstrap CI of the gain, from `scripts/incident_ci.py`:

| method | 45 min blockages | 2 h blockages |
|---|---|---|
| per-sensor output adapter (ours) | +0.20 [+0.13, +0.27], better in 69% of incidents | +0.27 [+0.17, +0.41], better in 82% |
| gradient steps on the output head | +0.00 [-0.01, +0.02] | -0.00 [-0.06, +0.05] |
| severe-slowdown rule | +0.13 [+0.06, +0.22] | +0.86 [+0.58, +1.16] |
| EWMA residual correction (external baseline, 3 lines, no detector) | +0.13 [+0.12, +0.15], better in 98% | +0.27 [+0.23, +0.32], better in 100% |

**Against a trivial baseline the adapter wins only on short blockages, and only by a little.** A
per-sensor exponentially weighted mean of the last 1-step errors, added to the forecast (`EWMAResidual`
in `src/adapt.py`, tuned on validation under the same normal-period constraint), comes close. On the
checkpoint above, adapter minus EWMA is +0.06 [-0.004, +0.13] on 45-minute blockages and
-0.005 [-0.10, +0.12] on 2 h blockages, and EWMA costs less on the normal period (15 min MAE 2.664 vs
2.666, static 2.663).

The CIs above cover incident-to-incident variation for one trained model. To include training
variance, four more models were trained with seeds 1 to 4 and tested on the same incidents
(`scripts/bay_check.py --dataset metr`). `scripts/seed_ci.py` pools them with a two-level bootstrap
(models, then incidents):

| 5 models, gain over static, mph, 95% CI | 45 min blockages | 2 h blockages |
|---|---|---|
| per-sensor output adapter (ours) | +0.23 [+0.16, +0.31] | +0.27 [+0.19, +0.38] |
| EWMA residual correction | +0.15 [+0.13, +0.18] | +0.32 [+0.24, +0.41] |
| adapter minus EWMA | +0.08 [+0.02, +0.15] | -0.05 [-0.12, +0.03] |
| adapter minus EWMA, per model | +0.06, +0.08, +0.07, +0.06, +0.13 | -0.01, -0.06, -0.08, -0.03, -0.06 |

The sign is the same in all five models: the adapter is ahead on 45-minute blockages and level with
or slightly behind EWMA on 2 h ones. The short-blockage edge is real but small, under 0.1 mph, and the
learned, detector-triggered update buys nothing over simple bias correction once a blockage lasts.

## Second dataset: PEMS-BAY

Graph WaveNet trained on PEMS-BAY with the same script and flags also reproduces the paper:
test MAE 1.30 / 1.64 / 1.95 mph (Wu et al.: 1.30 / 1.63 / 1.95). The online methods were then
rerun with every setting copied from METR-LA, no retuning (`scripts/bay_check.py`, 108 blockages
per length):

| gain in mph, 95% CI | 45 min blockages | 2 h blockages |
|---|---|---|
| EWMA vs static | +0.042 [+0.033, +0.050] | +0.073 [+0.064, +0.082] |
| per-sensor output adapter vs static | +0.028 [+0.014, +0.042] | +0.043 [+0.032, +0.054] |
| adapter minus EWMA | -0.014 [-0.029, +0.000] | -0.030 [-0.042, -0.019] |

A second PEMS-BAY model (seed 1, test MAE 1.31 / 1.65 / 1.98) points the same way: adapter minus EWMA
-0.020 [-0.035, -0.004] and -0.039 [-0.052, -0.026]. Pooled over the two models with `scripts/seed_ci.py`
(two models make the model-level resampling very coarse), it is -0.017 [-0.033, -0.002] on 45 min and
-0.035 [-0.048, -0.022] on 2 h blockages.

Both methods still help, by much less than on METR-LA, and here EWMA is ahead on both lengths, so the
adapter's small edge on short METR-LA blockages does not carry over. Since nothing was
retuned for PEMS-BAY, neither method is at its best there.

## Limitations

- All gains above are measured on synthetic blockages (5 adjacent sensors at 0.15x speed). Real,
  non-recurring incidents mined from the data have not been evaluated yet, and the severe-slowdown
  rule shows that a synthetic result can fail to carry over.
- Settings were tuned on the METR-LA validation period only; the choice among the final three
  adapter variants was made on test (`docs/EXPERIMENTS.md`).

## Layout

```
src/        data loading, Graph WaveNet wrapper, streaming replay, drift detection,
            online update policies, incident injection and mining, metrics
scripts/    training, tuning on validation, test experiments, confidence intervals, plots
app/        Streamlit dashboard: results pages and a live replay (python -m streamlit run app/Home.py)
docs/       EXPERIMENTS.md (every experiment and decision), TEAM_UPDATE.md (team summary)
results/    CSVs and figures; results/bay (PEMS-BAY), results/seeds (five METR-LA models)
checkpoints/  trained weights: metr_exp1_best_2.74.pth (METR-LA), bay_exp1_best_1.59.pth (PEMS-BAY)
third_party/Graph-WaveNet   the authors' code, as a submodule, unmodified
```

## Setup

The trained weights are included, so retraining is optional.

```
git clone --recurse-submodules https://github.com/emircabalak/adaptive-traffic-forecasting
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r requirements.txt
```

Data: download `metr-la.h5` (and `pems-bay.h5` for the second dataset) from the DCRNN Google Drive
folder linked in the Graph WaveNet README into `data/`, and the sensor graph files from the DCRNN
repository into `data/sensor_graph/`. Then for METR-LA:

```
python src/data.py
python -c "import sys; sys.path.insert(0,'src'); import data; data.convert_for_pandas3()"
python third_party/Graph-WaveNet/generate_training_data.py --output_dir=data/METR-LA --traffic_df_filename=data/metr-la-pd3.h5
python scripts/eval_baseline.py         # baseline accuracy with the included checkpoint
python scripts/run_experiments.py       # all variants in results/test_variants.jsonl
python scripts/incident_ci.py           # per-incident confidence intervals
python scripts/plots.py
python scripts/train_resumable.py       # only to retrain: about 2 h on a laptop GPU
```

`scripts/bay_check.py` runs the static model, EWMA and the adapter on either dataset with any
checkpoint, and `scripts/seed_ci.py` pools several models. The `scripts/start_*.ps1` files start the
long jobs in the background on Windows; each one can be run again after a shutdown and continues
where it stopped.

## References

- Wu et al., Graph WaveNet for Deep Spatial-Temporal Graph Modeling, IJCAI 2019.
- Li et al., Diffusion Convolutional Recurrent Neural Network, ICLR 2018 (METR-LA and PEMS-BAY).
- river (online machine learning in Python) for ADWIN and Page-Hinkley.
