"""Small Streamlit helpers shared by all pages."""
from __future__ import annotations

import streamlit as st


def setup_page(title: str, icon: str = "🚦") -> None:
    st.set_page_config(page_title=f"{title} · Adaptive traffic forecasting",
                       page_icon=icon, layout="wide")


def show_chart(fig, key=None) -> None:
    """Plotly chart that fills the width on old and new Streamlit versions."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_table(df, **kwargs) -> None:
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except Exception:
        st.dataframe(df, use_container_width=True, **kwargs)


def missing_file(name: str) -> None:
    st.error(f"`results/{name}` was not found. Start the dashboard from the repository root "
             f"(`streamlit run app/Home.py`) and make sure `results/` is present.")
    st.stop()


def show_image(path, caption=None) -> None:
    try:
        st.image(str(path), caption=caption, width="stretch")
    except Exception:
        st.image(str(path), caption=caption, use_container_width=True)
