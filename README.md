# Adaptive traffic speed forecasting under sudden disruptions

Course project, Adaptive Data Processing (DE0297), Riga Technical University.

A Graph WaveNet forecaster trained on METR-LA (and checked on PEMS-BAY) is run as if it were live, one 5-minute step at a
time. A drift detector watches its own forecast errors, and when something like an accident
throws the forecasts off, a small online update corrects them while the disruption is still
going on, without retraining and without making normal periods worse.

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
