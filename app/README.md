# Dashboard

Run from the repository root:

    .venv\Scripts\python -m pip install -r app\requirements.txt
    .venv\Scripts\python -m streamlit run app\Home.py

Reads only `results/*.csv` (no torch, no dataset). Tests: `python -m pytest tests -q`.
