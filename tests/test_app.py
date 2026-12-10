"""Smoke tests: every page runs without exceptions on the real results/ folder.
Run from the repository root:  python -m pytest tests -q"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = ["app/Home.py", "app/pages/1_Experiments.py", "app/pages/2_Error_sources.py",
         "app/pages/3_Detector.py", "app/pages/4_Tuning.py", "app/pages/5_Incidents.py",
         "app/pages/6_Live_replay.py"]


@pytest.mark.skipif(not (ROOT / "results" / "metrics.csv").exists(), reason="results/ not present")
@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
