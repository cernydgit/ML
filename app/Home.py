"""Vstupní bod webového UI:  uv run streamlit run app/Home.py"""

import streamlit as st

from mlfx.paths import list_model_dirs, list_symbol_files, models_dir, symbols_dir
from mlfx.ui import rel


def home() -> None:
    st.title("mlfx – predikce směru trhu")
    st.markdown(
        """
Tři kroky, každý má vlastní stránku s parametry a výsledkem:

1. **Generování dat** – syntetické svíčky ve formátu MetaTraderu 4 (výchozí 5 let M15 ≈ 125 tis. svíček)
   a interaktivní graf s JMA 5 / 50 / 500.
2. **Trénink** – volitelné featury (JMA, sklon JMA, JMACD, RSI…), PyTorch model (MLP / LSTM / Transformer),
   živá křivka učení, uložení modelu.
3. **Backtest** – model na všech datech (train, val i out-of-sample test), obchody v grafu a metriky po částech.

Každá stránka jde spustit i samostatně, např. `uv run streamlit run app/pages/1_generate.py`.
        """
    )
    c1, c2 = st.columns(2)
    c1.metric("Soubory se symboly", len(list_symbol_files()), help=rel(symbols_dir()))
    c2.metric("Uložené modely", len(list_model_dirs()), help=rel(models_dir()))


st.set_page_config(page_title="mlfx", page_icon="📈", layout="wide")
nav = st.navigation(
    [
        st.Page(home, title="Přehled", icon="🏠", default=True),
        st.Page("pages/1_generate.py", title="1 · Generování dat", icon="🧪"),
        st.Page("pages/2_train.py", title="2 · Trénink", icon="🧠"),
        st.Page("pages/3_backtest.py", title="3 · Backtest", icon="📊"),
    ]
)
nav.run()
