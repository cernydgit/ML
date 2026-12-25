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


# sloupec metrik → (popisek v tabulce, vysvětlivka)
METRIC_LABELS = {
    "trades": ("obchodů", "Počet uzavřených obchodů v dané části."),
    "total_pips": ("zisk (pips)", "Součet zisků a ztrát všech obchodů po odečtení spreadu."),
    "avg_pips": ("průměr/obchod", "Očekávaný zisk jednoho obchodu v pipech (expectancy)."),
    "win_rate_%": ("úspěšnost %", "Podíl ziskových obchodů."),
    "profit_factor": ("profit factor", "Hrubý zisk / hrubá ztráta. Nad 1 = ziskové, nad 1,5 = dobré."),
    "avg_win_pips": ("prům. zisk", "Průměrný ziskový obchod v pipech."),
    "avg_loss_pips": ("prům. ztráta", "Průměrný ztrátový obchod v pipech."),
    "payoff": ("payoff", "Průměrný zisk / průměrná ztráta. S úspěšností určuje, zda strategie vydělává."),
    "max_loss_streak": ("ztrát v řadě", "Nejdelší série ztrátových obchodů za sebou."),
    "avg_hold_bars": ("držení (svíček)", "Průměrná doba držení obchodu ve svíčkách."),
    "return_%": ("výnos %", "Zisk v % účtu bez páky (jedna pozice = nominál rovný ceně na začátku části)."),
    "annual_return_%": ("výnos % p.a.", "Výnos přepočtený na jeden rok."),
    "max_drawdown_pips": ("max. drawdown", "Největší pokles equity od předchozího maxima, v pipech."),
    "max_drawdown_%": (
        "max. drawdown %",
        "Největší pokles účtu v % jeho předchozího maxima (bez páky; s pákou L je zhruba L× větší).",
    ),
    "max_dd_days": ("nejdelší DD (dny)", "Nejdelší doba pod předchozím maximem equity, v kalendářních dnech."),
    "recovery_factor": (
        "recovery factor",
        "Zisk / max. drawdown (obojí v pipech). Kolikrát zisk pokryje nejhorší pokles.",
    ),
    "calmar": ("Calmar", "Roční výnos % / max. drawdown %. Nad 1 = dobré."),
    "sharpe": ("Sharpe", "Průměr / směrodatná odchylka denních změn účtu, anualizováno (√260). Nad 1 = dobré."),
    "sortino": ("Sortino", "Jako Sharpe, ale penalizuje jen poklesy (downside odchylka)."),
    "exposure_%": ("v trhu %", "Podíl svíček, kdy byla otevřená aspoň jedna pozice."),
    "long_%": ("long %", "Podíl obchodů na nákup."),
    "buy_hold_pips": ("buy & hold (pips)", "Pro srovnání: zisk z prostého nákupu na začátku a prodeje na konci části."),
}


def format_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    labels = {k: v[0] for k, v in METRIC_LABELS.items()}
    names = {"train": "train (učení)", "val": "val (early stopping)", "test": "test (out of sample)", "all": "celkem"}
    out = metrics.rename(columns=labels).rename(index=names).astype(float).round(2)
    out.index.name = "část"
    return out


def metrics_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Metriky otočené pro zobrazení: řádek = metrika, sloupce = části a vysvětlivka."""
    out = format_metrics(metrics).T
    out.columns.name = None
    out.index.name = "metrika"
    out["co to je"] = out.index.map(dict(METRIC_LABELS.values()))
    return out
