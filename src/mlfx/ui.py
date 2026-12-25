"""Sdílené pomůcky pro Streamlit stránky v ``app/``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from .mt4 import read_mt4_csv
from .paths import project_root


def page_setup(title: str, icon: str = "📈") -> None:
    st.set_page_config(page_title=f"mlfx · {title}", page_icon=icon, layout="wide")


def show_chart(html: str, height: int, download_name: str | None = None) -> None:
    """Vloží HTML graf (Lightweight Charts) a nabídne ho ke stažení jako samostatnou stránku."""
    # HTML generuje charts.py (žádný uživatelský vstup), takže iframe s JavaScriptem je v pořádku.
    st.iframe(html, height=height + 50)
    if download_name:
        st.download_button("Stáhnout graf jako HTML", html, file_name=download_name, mime="text/html")


@st.cache_data(show_spinner="Načítám data…", max_entries=8)
def cached_bars(path: str, mtime: float) -> pd.DataFrame:
    return read_mt4_csv(path)


def load_bars(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    return cached_bars(str(p), p.stat().st_mtime)


def rel(path: str | Path) -> str:
    """Cesta relativně ke kořeni projektu (kratší popisky v UI)."""
    try:
        return str(Path(path).resolve().relative_to(project_root())).replace("\\", "/")
    except ValueError:
        return str(path)


def default_symbol_index(names: list[str], preferred: str | None) -> int:
    """Index souboru pro výběr: naposledy vygenerovaný, jinak první syntetický, jinak první."""
    if preferred and rel(preferred) in names:
        return names.index(rel(preferred))
    return next((i for i, n in enumerate(names) if "SYNTH" in n), 0)


def parse_int_list(text: str) -> list[int]:
    values = [int(float(x)) for x in text.replace(";", ",").split(",") if x.strip()]
    if any(v < 1 for v in values):
        raise ValueError("Periody musí být kladné.")
    return values


def format_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    labels = {
        "trades": "obchodů",
        "total_pips": "zisk (pips)",
        "avg_pips": "průměr/obchod",
        "win_rate_%": "úspěšnost %",
        "profit_factor": "profit factor",
        "max_drawdown_pips": "max. drawdown",
        "sharpe": "Sharpe (denní, ročně)",
        "long_%": "long %",
        "buy_hold_pips": "buy & hold (pips)",
    }
    names = {"train": "train (učení)", "val": "val (early stopping)", "test": "test (out of sample)", "all": "celkem"}
    out = metrics.rename(columns=labels).rename(index=names).astype(float).round(2)
    out.index.name = "část"
    return out
