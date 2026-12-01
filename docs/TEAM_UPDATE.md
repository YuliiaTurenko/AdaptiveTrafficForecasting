# Update on the forecasting and online adaptation part

Hi all, here's where my part stands and what changed compared with the original spec. Code and
full notes are in the repo: `docs/EXPERIMENTS.md` (every
experiment, the hypothesis behind it and the result) and `results/` (CSVs and figures).

## Baseline

Graph WaveNet trained with the authors' code and settings reproduces the paper on METR-LA:
test MAE 2.70 / 3.10 / 3.53 mph at 15 / 30 / 60 min, against 2.69 / 3.07 / 3.53 in the paper.
The authors' code needed one compatibility fix for current PyTorch, done from our side
(`src/gwn.py`); their files are untouched.

## Streaming setup

`src/replay.py` replays the test split step by step. A forecast's ground truth is only released
once its target time has passed, and two automated checks confirm that nothing sees future
data. Synthetic incidents follow the spec (5 adjacent sensors at 0.15x speed for 45 minutes).
I also added 2-hour incidents, because real incidents are often long (the data contains a real
one on 18 June 2012 that lasted over 5 hours).

## What changed from the spec, and why

1. The spec's update (a few gradient steps on the output head) doesn't help. On test it is
   within noise of the static model and slightly worsens the normal period. The head is shared
   by all 207 sensors, so it can't correct 5 of them without moving the rest.
2. Our update is now a small per-sensor adapter on the output: two numbers per sensor that pull
   the forecast towards the latest observed speed and shift it. Graph WaveNet itself stays
   completely frozen. The adapter only touches the 15 and 30 minute outputs; forecasts an hour
   ahead mostly cross the end of the incident, where a correction does more harm than good.
3. Detection still uses river's PageHinkley on the 5-minute-ahead error, as in the spec, but each
   sensor's error is normalised by its usual error at that time of day, and a sensor only counts
   when a neighbouring sensor agrees. This catches more incidents and catches them earlier.
4. After an alarm the adapter keeps updating for 30 minutes on the newest data, then fades back
   to zero within about half an hour.

## Results on the test split

Disrupted-period MAE averaged over 15/30/60 min, improvement over the static model, synthetic
blockages:

| variant | 45 min incidents | 2 h incidents | normal period, 15 min |
|---|---|---|---|
| naive fine-tuning (b) | 3.37 mph worse | 2.20 mph worse | 1.85 mph worse |
| spec's head-only update (c) | no change | no change | 0.03 mph worse |
| ours: node adapter | 0.19 mph better | 0.27 mph better | 0.004 mph worse |
| EWMA bias correction (simple baseline) | 0.13 mph better | 0.27 mph better | 0.001 mph worse |

The EWMA line is the important one for the presentation. It's a three-line method with no
detector and no training: each sensor's recent 5-minute-ahead errors are averaged and added to
its forecast. It gets most of the adapter's gain. Over five independently trained models, with
95 % confidence intervals, the adapter is ahead of EWMA on 45-minute blockages by 0.08 mph
[0.02, 0.15] and level with it on 2 h blockages (-0.05 [-0.12, +0.03]). So the honest summary is:
online correction helps, the learned version is only slightly better than the simplest one, and
only on short blockages.

On PEMS-BAY (second dataset, same settings, no retuning) the baseline again matches the paper
(MAE 1.30 / 1.64 / 1.95) and both methods still help, by much less, with EWMA slightly ahead. A second PEMS-BAY model confirms this: EWMA is ahead on both 45 min and 2 h blockages (pooled adapter minus EWMA -0.017 and -0.035 mph, both intervals below zero).

The severe-slowdown rule from the earlier update (0.85 mph better on 2 h blockages) should not be
presented as a result about real traffic. On real deep slowdowns in the data, Graph WaveNet's own
forecast is already better than that rule's "hold the last speed" at every duration. Its gain
comes from how unrealistic the synthetic blockages are (instant drop, no build-up on neighbours).

Why the gains stay small: most of the disrupted error comes from forecasts made before an incident
started, and from forecasts that cross the moment it clears. No online method can know either.
On the validation period, 82 % of the 60-minute error comes from forecasts issued before the
onset.

Figures: `results/fig_mae_bars_dur9.png` and `..._dur24.png` (averages), example incidents
`results/fig_incident_seed0_dur9_6.png` and `..._dur24_5.png` (best cases) and `..._dur24_9.png`
(typical). Full numbers and confidence intervals are in the README.

## Still open

- Real (mined) incidents as a test scenario; the mining works but needs tighter thresholds.
- The dashboard.

Questions welcome. If anyone wants to rerun something, every long job can be stopped and
resumed; the commands are in the README.
