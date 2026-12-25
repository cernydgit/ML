"""Krok 3 – aplikuje uložený model na všechna data (train, val i out-of-sample test) a obchoduje.

Spuštění samostatně:  uv run streamlit run app/pages/3_backtest.py
"""

import json
from pathlib import Path

import streamlit as st

from mlfx.backtest import SIZINGS, BacktestConfig
from mlfx.benchmarks import BENCHMARK_INFO, MODEL
from mlfx.paths import list_model_dirs, list_symbol_files
from mlfx.pipeline import backtest_chart_html, backtest_model
from mlfx.ui import format_metrics, metrics_table, page_setup, parse_int_list, rel, show_chart

page_setup("Backtest", "📊")
st.title("3 · Backtest modelu")
st.caption(
    "Signál svíčky t vychází jen z dat do jejího close, obchod se provede na open svíčky t+1. "
    "Opačný signál zavírá pozice, stejný může přidávat (pyramidování). Hranice train / val / test "
    "jsou v grafu vyznačené a metriky jsou počítané zvlášť pro každou část."
)

models = list_model_dirs()
if not models:
    st.warning("Není žádný uložený model. Natrénuj ho na stránce 2 · Trénink.")
    st.stop()


def model_label(p: Path) -> str:
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    return f"{p.name}  ·  {cfg['model']['kind']}, okno {cfg['window']}, horizont {cfg['horizon']}, ztráta {cfg['loss']}"


labels = [model_label(p) for p in models]
preferred = st.session_state.get("model_dir")
model_index = next((i for i, p in enumerate(models) if str(p) == preferred), 0)
d = BacktestConfig()

with st.form("backtest"):
    choice = st.selectbox("Model (nejnovější nahoře)", labels, index=model_index)
    model_dir = models[labels.index(choice)]
    files = ["(data z tréninku)"] + [rel(f) for f in list_symbol_files()]
    data_choice = st.selectbox(
        "Data", files, help="Jiný soubor se celý bere jako out-of-sample test (např. nově vygenerovaná řada)."
    )
    sizing = st.radio(
        "Velikost pozice", SIZINGS, horizontal=True,
        format_func={"proportional": "podle signálu (spojitá)", "threshold": "celé pozice nad prahem"}.get,
        help="Spojitá: pozice = signál (u modelů se škálováním volatilitou včetně něj), omezená na ±max. pozic – "
        "přesně to, co optimalizuje ztráta sharpe. Prahová: celá pozice, když |signál| > práh, s pyramidováním.",
    )  # fmt: skip
    c1, c2, c3, c4, c5 = st.columns(5)
    threshold = c1.number_input(
        "Práh signálu", 0.0, 10.0, d.threshold, 0.01, help="|signál| musí být větší, jinak bez pozice."
    )
    max_pos = c2.number_input(
        "Max. pozic", 1, 100, d.max_positions,
        help="Prahová: pyramidování ve směru signálu. Spojitá: největší povolená velikost pozice.",
    )  # fmt: skip
    spread = c3.number_input("Spread (pips)", 0.0, 100.0, d.spread_pips, 0.1)
    max_hold = c4.number_input("Max. držení (svíček, 0 = ∞)", 0, 100000, d.max_hold, help="Jen prahový režim.")
    exit_weak = c5.checkbox("Zavřít při slabém signálu", d.exit_on_weak, help="Jen prahový režim.")
    jma_text = st.text_input("JMA v grafu", "5, 50, 500")
    submitted = st.form_submit_button("Spustit backtest", type="primary")

if submitted:
    bt = BacktestConfig(float(threshold), int(max_pos), float(spread), bool(exit_weak), int(max_hold), sizing)
    symbol_file = None if data_choice.startswith("(") else list_symbol_files()[files.index(data_choice) - 1]
    try:
        periods = parse_int_list(jma_text)
        with st.spinner("Počítám signál a simuluji obchody…"):
            run = backtest_model(model_dir, bt, symbol_file)
            data_name = rel(symbol_file or run.meta["config"]["symbol_file"])
            html = backtest_chart_html(run, periods, title=f"{model_dir.name} · {data_name}")
    except (ValueError, FileNotFoundError) as exc:
        st.error(str(exc))
        st.stop()
    st.session_state["bt"] = {"run": run, "html": html, "name": model_dir.name}

PART_NAMES = {"train": "train (učení)", "val": "val (early stopping)", "test": "test (out of sample)"}


def show_comparison(comparison) -> None:
    st.subheader("Srovnání s jednoduchými strategiemi")
    parts = list(dict.fromkeys(comparison.index.get_level_values(0)))
    part = st.segmented_control(
        "Část dat", parts, default="test" if "test" in parts else parts[-1], format_func=PART_NAMES.get,
        key="cmp_part",
    ) or parts[-1]  # fmt: skip
    table = comparison.loc[part].astype(float)
    ranked = table["total_pips"].rank(ascending=False, method="min")
    rank = int(ranked[MODEL])
    beaten = [n for n in table.index if n != MODEL and table.loc[n, "total_pips"] < table.loc[MODEL, "total_pips"]]
    message = f"Model je v části **{PART_NAMES[part]}** podle zisku na **{rank}. místě z {len(table)}**."
    if rank == 1:
        st.success(message + " Porazil všechny srovnávací strategie.")
    elif not beaten:
        st.error(message + " Nepřekonal ani jednu srovnávací strategii.")
    else:
        st.warning(message + f" Překonal: {', '.join(beaten)}.")
    out = format_metrics(table)
    out.index.name = "strategie"
    out["co to je"] = [BENCHMARK_INFO.get(n, "Signál natrénovaného modelu.") for n in out.index]
    st.dataframe(
        out, width="stretch", column_config={"co to je": st.column_config.TextColumn(width="large")},
    )  # fmt: skip
    st.caption(
        "Všechny strategie mají stejná pravidla jako model (práh, spread, max. pozic, max. držení) a každá část "
        "se simuluje samostatně – pozice se na konci části zavřou, proto se čísla modelu mohou mírně lišit "
        "od tabulky výše."
    )


state = st.session_state.get("bt")
if state:
    run = state["run"]
    metrics = format_metrics(run.result.metrics)
    test_row = "test (out of sample)" if "test (out of sample)" in metrics.index else metrics.index[0]
    m = metrics.loc[test_row]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Test: zisk (pips)", f"{m['zisk (pips)']:,.0f}")
    c2.metric("Test: profit factor", f"{m['profit factor']:.2f}")
    c3.metric("Test: úspěšnost", f"{m['úspěšnost %']:.1f} %")
    c4.metric("Test: obchodů", f"{m['obchodů']:,.0f}")
    c5.metric("Test: max. drawdown", f"{m['max. drawdown %']:.2f} %", help="V % předchozího maxima účtu, bez páky.")
    c6.metric("Test: Sharpe", f"{m['Sharpe']:.2f}")
    table = metrics_table(run.result.metrics)
    st.dataframe(
        table, width="stretch", height=35 * (len(table) + 1) + 3,
        column_config={"co to je": st.column_config.TextColumn(width="large")},
    )  # fmt: skip
    if run.comparison is not None and len(run.comparison):
        show_comparison(run.comparison)
    show_chart(state["html"], height=520 + 150 + 110, download_name=f"backtest_{state['name']}.html")
    trades = run.result.trades
    with st.expander(f"Obchody ({len(trades):,})"):
        st.dataframe(trades.drop(columns=["entry_idx", "exit_idx"]), width="stretch", height=360)
        st.download_button("Stáhnout obchody (CSV)", trades.to_csv(index=False), f"trades_{state['name']}.csv")
