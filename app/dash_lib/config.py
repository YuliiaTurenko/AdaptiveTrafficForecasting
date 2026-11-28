"""Constants shared by all dashboard pages: paths, method names, colours."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # app/dash_lib/config.py -> repo root
RESULTS = ROOT / "results"

HORIZONS = ["15min", "30min", "60min"]
HORIZON_LABELS = {"15min": "15 min", "30min": "30 min", "60min": "60 min"}
DURATIONS = {9: "45-min blockages", 24: "2-hour blockages"}
DURATION_COLORS = {9: "#7aa6dc", 24: "#1f4e8c"}

NORMAL_LIMIT = 0.005  # mph; max allowed normal-period MAE increase at 15 min (docs/EXPERIMENTS.md)
MAPE_FLOOR = 5.0      # mph; denominator floor used for MAPE (src/metrics.py)

# Order matters: it is the display order everywhere.
VARIANTS = {
    "static": dict(
        label="Static (a)", color="#2a78d6",
        about="Frozen Graph WaveNet that is never updated. The reference for every gain."),
    "naive": dict(
        label="Naive fine-tuning (b)", color="#eb6834",
        about="All weights are updated at every step, with no detector and no anchor."),
    "head": dict(
        label="Head-only update (c)", color="#1baf7a",
        about="The original spec method: only the output head is updated (Huber loss with an "
              "L2 anchor), triggered by the drift detector."),
    "head-reset": dict(
        label="Head-only + reset", color="#8e6bbf",
        about="Head-only update that restores the original head once the errors are back in "
              "their normal band. A reference variant."),
    "node-global": dict(
        label="Node adapter (ours)", color="#eda100",
        about="Per-sensor output adapter on top of the frozen model. After an alarm it pulls "
              "forecasts towards the last observed speed on flagged sensors, up to 30 min "
              "ahead, and fades out. Chosen as 'ours' on the test split."),
    "node-safe": dict(
        label="Node adapter, safe", color="#5aa6a0",
        about="Finalist with local training, an evidence gate and a higher detector threshold: "
              "a larger margin on the normal period."),
    "node-strong": dict(
        label="Node adapter, strong", color="#b5651d",
        about="Finalist with the strongest correction on 2 h blockages; slightly over the "
              "normal-period limit on the test split."),
    "rule-severe": dict(
        label="Severe-slowdown rule", color="#e87ba4",
        about="A rule, not a learned update: after an alarm it pulls forecasts to the last "
              "observed speed on sensors below 30 % of their usual speed. Strong on 2 h "
              "blockages, but the gain is specific to synthetic incidents."),
}
ORDER = {v: i for i, v in enumerate(VARIANTS)}


def label(variant: str) -> str:
    return VARIANTS.get(variant, {}).get("label", variant)


def color(variant: str) -> str:
    return VARIANTS.get(variant, {}).get("color", "#888888")


def sort_variants(variants) -> list:
    return sorted(variants, key=lambda v: ORDER.get(v, 99))

# Error-source diagnostic (docs/EXPERIMENTS.md E1)
WHEN_ORDER = ["issued before onset", "issued during incident", "issued after release"]
WHEN_COLORS = {"issued before onset": "#eb6834", "issued during incident": "#2a78d6",
               "issued after release": "#1baf7a"}

# Drift detector naming
KIND_LABELS = {"ph": "Page-Hinkley", "adwin": "ADWIN"}
AGG_LABELS = {
    "mean": "mean of one-step errors", "max": "max of one-step errors",
    "top3": "top-3 mean", "top5": "top-5 mean", "top10": "top-10 mean", "top20": "top-20 mean",
    "nbrmax": "neighbour-confirmed max", "nbrtop3": "neighbour-confirmed top-3 mean",
}

STEP_MINUTES = 5
SERIES_START = "2012-03-01 00:00"  # first METR-LA timestamp; step index -> time
