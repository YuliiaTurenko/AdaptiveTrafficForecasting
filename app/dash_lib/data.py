"""Cached loaders for files in results/. Every loader returns None if the file is missing."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .config import RESULTS


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float) -> pd.DataFrame:  # mtime is only a cache key
    return pd.read_csv(path)


def load_csv(name: str):
    path = RESULTS / name
    if not path.exists():
        return None
    return _read_csv(str(path), path.stat().st_mtime)


def load_metrics():
    return load_csv("metrics.csv")


def load_baseline():
    return load_csv("baseline_eval.csv")


import ast  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402


@st.cache_data(show_spinner=False)
def _read_json(path: str, mtime: float) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_json(name: str):
    path = RESULTS / name
    if not path.exists():
        return None
    return _read_json(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def _read_incidents(key: tuple) -> pd.DataFrame:  # key = ((path, mtime), ...) is only a cache key
    frames = []
    for path, _ in key:
        m = re.search(r"incidents_seed(\d+)_dur(\d+)\.csv$", path)
        df = pd.read_csv(path)
        df["seed"], df["dur"] = int(m.group(1)), int(m.group(2))
        df["sensors"] = df["sensors"].map(lambda s: ", ".join(str(x) for x in ast.literal_eval(s)))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_incidents():
    files = sorted(RESULTS.glob("incidents_seed*_dur*.csv"))
    if not files:
        return None
    return _read_incidents(tuple((str(f), f.stat().st_mtime) for f in files))
