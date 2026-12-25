"""Krok 2 – natrénuje model (PyTorch) na zvoleném symbolu s volitelnými featurami.

Průběh učení se kreslí živě po každé epoše. Model se uloží do ``models/<název>/``.
Spuštění samostatně:  uv run streamlit run app/pages/2_train.py
"""

import time

import pandas as pd
import streamlit as st
import torch

import mlfx.features as feature_module
from mlfx.charts import learning_curve_figure
from mlfx.dataset import TARGETS
from mlfx.features import DEFAULT_FEATURES
from mlfx.models import LOSSES, MODEL_KINDS, ModelConfig
from mlfx.paths import list_symbol_files, models_dir
from mlfx.pipeline import default_model_name, train_and_save
from mlfx.training import EpochStats, TrainConfig
from mlfx.ui import default_symbol_index, page_setup, rel

page_setup("Trénink", "🧠")
st.title("2 · Trénink modelu")
st.caption(
    "Chronologické rozdělení train → val → test. Early stopping a výběr nejlepší epochy běží jen na validaci, "
    "test (out of sample) model při učení nevidí."
)

files = list_symbol_files()
if not files:
    st.warning("Nejsou žádná data. Nejdřív je vygeneruj na stránce 1 · Generování dat.")
    st.stop()

SUGGESTED = [
    "ret", "range", "hour", "jma:5", "jma:15", "jma:50", "jma:150", "jma:500", "jma_slope:5", "jma_slope:50",
    "jma_slope:500", "jmacd:50:5", "jmacd:500:50", "rsi:14", "rsi:50",
]  # fmt: skip
d = TrainConfig()
names = [rel(f) for f in files]
file_index = default_symbol_index(names, st.session_state.get("gen_file"))

with st.form("train"):
    c1, c2, c3 = st.columns([3, 1, 2])
    symbol = c1.selectbox("Data", names, index=file_index)
    max_bars = c2.number_input("Posledních N svíček (0 = vše)", 0, 10**7, d.max_bars, 1000)
    name = c3.text_input("Název modelu (prázdné = automaticky)", "")

    c1, c2 = st.columns([3, 2])
    features = c1.multiselect("Featury", SUGGESTED, default=DEFAULT_FEATURES)
    extra = c2.text_input("Další featury (čárkou)", "", help="Např. jma:200:50, jmacd:100:10, rsi:30")
    with st.expander("Nápověda k featurám"):
        st.markdown(feature_module.__doc__)

    st.markdown("**Úloha**")
    c1, c2, c3, c4, c5 = st.columns(5)
    window = c1.number_input("Okno (svíček)", 1, 1000, d.window, help="Kolik posledních svíček featur model vidí.")
    horizon = c2.number_input("Horizont cíle", 1, 1000, d.horizon, help="O kolik svíček dopředu se předpovídá.")
    target = c3.selectbox("Cíl", TARGETS, help="return = log výnos za horizont, swing = původní 'difference'.")
    loss = c4.selectbox("Ztráta", LOSSES, help="profit = maximalizace zisku pozice softsign(výstup).")
    cost = c5.number_input("Náklad pozice (profit)", 0.0, 5.0, d.cost, 0.01, help="Dřívější min_profit.")

    st.markdown("**Model**")
    c1, c2, c3, c4, c5 = st.columns(5)
    kind = c1.selectbox("Architektura", MODEL_KINDS)
    hidden = c2.number_input("Šířka (hidden)", 4, 4096, d.model.hidden, 8)
    layers = c3.number_input("Vrstev", 1, 12, d.model.layers)
    dropout = c4.number_input("Dropout", 0.0, 0.9, d.model.dropout, 0.05)
    heads = c5.number_input("Hlav (transformer)", 1, 16, d.model.heads)

    st.markdown("**Učení**")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    epochs = c1.number_input("Max. epoch", 1, 10000, d.epochs)
    batch = c2.number_input("Batch", 16, 65536, d.batch_size, 128)
    lr = c3.number_input("Learning rate", 1e-6, 1.0, d.lr, format="%.5f")
    wd = c4.number_input("Weight decay", 0.0, 1.0, d.weight_decay, format="%.5f")
    patience = c5.number_input("Patience", 1, 1000, d.patience, help="Epoch bez zlepšení validace do zastavení.")
    seed = c6.number_input("Seed", 0, 10**9, d.seed)
    c1, c2, c3 = st.columns(3)
    train_frac = c1.slider("Podíl train", 0.1, 0.9, d.train_frac, 0.05)
    val_frac = c2.slider("Podíl val", 0.05, 0.5, d.val_frac, 0.05)
    devices = ["auto", "cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    device = c3.selectbox("Zařízení", devices, help="auto = GPU, pokud je k dispozici")
    submitted = st.form_submit_button("Spustit trénink", type="primary")

if submitted:
    specs = list(features) + [s.strip() for s in extra.split(",") if s.strip()]
    cfg = TrainConfig(
        symbol_file=str(files[names.index(symbol)]), features=specs, window=int(window), horizon=int(horizon),
        target=target, loss=loss, cost=float(cost),
        model=ModelConfig(kind, int(hidden), int(layers), float(dropout), int(heads)),
        epochs=int(epochs), batch_size=int(batch), lr=float(lr), weight_decay=float(wd), patience=int(patience),
        train_frac=float(train_frac), val_frac=float(val_frac), max_bars=int(max_bars), seed=int(seed), device=device,
    )  # fmt: skip
    try:
        cfg.validate()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    model_name = name.strip() or default_model_name(cfg)

    st.info(f"Trénuji `{model_name}` … (přerušit lze tlačítkem **Stop** vpravo nahoře – model se pak neuloží)")
    progress = st.progress(0.0, text="Připravuji featury a data…")
    curve = st.empty()
    last = st.empty()
    history: list[dict] = []

    last_draw = [0.0]

    def on_epoch(s: EpochStats) -> None:
        history.append(s.__dict__.copy())
        progress.progress(min(s.epoch / cfg.epochs, 1.0), text=f"Epocha {s.epoch}/{cfg.epochs} · {s.seconds:.2f} s")
        # Překreslit nejvýš ~2× za sekundu, aby rychlé epochy nezahltily prohlížeč.
        if time.monotonic() - last_draw[0] > 0.5:
            last_draw[0] = time.monotonic()
            curve.plotly_chart(learning_curve_figure(history), key=f"curve-{s.epoch}")
            last.dataframe(pd.DataFrame(history).tail(5).set_index("epoch").round(4), width="stretch")

    try:
        result = train_and_save(cfg, model_name, on_epoch=on_epoch)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    progress.progress(1.0, text="Hotovo")
    st.session_state["train_result"] = {
        "dir": str(result.model_dir), "meta": result.meta, "history": history,
    }  # fmt: skip
    st.session_state["model_dir"] = str(result.model_dir)
    curve.empty()
    last.empty()

res = st.session_state.get("train_result")
if res:
    meta = res["meta"]
    st.success(
        f"Model uložen do `{rel(res['dir'])}` · nejlepší epocha {meta['best_epoch']} · zařízení {meta['device']}"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vzorků train", f"{meta['samples']['train']:,}")
    c2.metric("Vzorků val", f"{meta['samples']['val']:,}")
    c3.metric("Vzorků test (nepoužito)", f"{meta['samples']['test']:,}")
    best = next((h for h in res["history"] if h["epoch"] == meta["best_epoch"]), None)
    if best:
        c4.metric("Val hit rate (nejlepší)", f"{100 * best['val_hit_rate']:.1f} %")
    st.plotly_chart(learning_curve_figure(res["history"]), key="curve-final")
    with st.expander("Hranice train / val / test"):
        st.json(meta["split_times"])
    st.caption(f"Další krok: **3 · Backtest** (modely jsou v `{rel(models_dir())}`).")
