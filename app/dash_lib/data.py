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
