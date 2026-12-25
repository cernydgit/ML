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
from mlfx.settings import load_settings, reset_settings, save_settings, settings_path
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
devices = ["auto", "cpu"] + (["cuda"] if torch.cuda.is_available() else [])

# Parametry se pamatují mezi spuštěními v settings/train.json (uloží se při každém spuštění tréninku).
SETTINGS = "train"
DEFAULTS = {
    "symbol": "", "max_bars": d.max_bars, "features": list(DEFAULT_FEATURES), "extra": "",
    "window": d.window, "horizon": d.horizon, "target": d.target, "loss": d.loss, "cost": d.cost,
    "kind": d.model.kind, "hidden": d.model.hidden, "layers": d.model.layers, "dropout": d.model.dropout,
    "heads": d.model.heads, "epochs": d.epochs, "batch": d.batch_size, "lr": d.lr, "weight_decay": d.weight_decay,
    "patience": d.patience, "seed": d.seed, "train_frac": d.train_frac, "val_frac": d.val_frac, "device": d.device,
    "spread_pips": d.spread_pips, "vol_scale": d.vol_scale, "vol_span": d.vol_span, "sample_stride": d.sample_stride,
}  # fmt: skip
saved = load_settings(SETTINGS, DEFAULTS)
_raw = settings_path(SETTINGS)
if _raw.exists() and '"spread_pips"' not in _raw.read_text(encoding="utf-8"):
    # nastavení z doby před ztrátou sharpe: převzít nové výchozí ztrátu a horizont, zbytek ponechat
    saved.update(loss=d.loss, horizon=d.horizon)


def option_index(options: list, value, fallback: int = 0) -> int:
    return options.index(value) if value in options else fallback


# Právě vygenerovaný soubor má přednost, jinak naposledy použitý.
gen_file = st.session_state.get("gen_file")
file_index = (
    default_symbol_index(names, gen_file) if gen_file or saved["symbol"] not in names else names.index(saved["symbol"])
)

# Skryje nápovědu „Press Enter to submit form“: hodnoty převezme tlačítko, Enter by rovnou spustil trénink.
st.html("<style>[data-testid='InputInstructions'] { display: none; }</style>")

with st.form("train"):
    c1, c2, c3 = st.columns([3, 1, 2])
    symbol = c1.selectbox("Data", names, index=file_index)
    max_bars = c2.number_input("Posledních N svíček (0 = vše)", 0, 10**7, saved["max_bars"], 1000)
    name = c3.text_input(
        "Název modelu (prázdné = automaticky)", "",
        help="Neukládá se – stejný název by příští trénink přepsal předchozí model.",
    )  # fmt: skip

    c1, c2 = st.columns([3, 2])
    features = c1.multiselect("Featury", SUGGESTED, default=[f for f in saved["features"] if f in SUGGESTED])
    extra = c2.text_input("Další featury (čárkou)", saved["extra"], help="Např. jma:200:50, jmacd:100:10, rsi:30")
    with st.expander("Nápověda k featurám"):
        st.markdown(feature_module.__doc__)

    st.markdown("**Úloha**")
    c1, c2, c3, c4, c5 = st.columns(5)
    window = c1.number_input(
        "Okno (svíček)", 1, 1000, saved["window"], help="Kolik posledních svíček featur model vidí."
    )
    horizon = c2.number_input(
        "Horizont cíle", 1, 1000, saved["horizon"],
        help="O kolik svíček dopředu se předpovídá. U ztráty sharpe 1 = pozice se přehodnocuje každou svíčku, "
        "přesně jako v backtestu.",
    )  # fmt: skip
    target = c3.selectbox(
        "Cíl", TARGETS, index=option_index(list(TARGETS), saved["target"]),
        help="return = log výnos za horizont, swing = původní 'difference'.",
    )  # fmt: skip
    loss = c4.selectbox(
        "Ztráta", LOSSES, index=option_index(list(LOSSES), saved["loss"]),
        help="sharpe = maximalizace Sharpe ratia výnosů po nákladech za obrat (doporučeno), "
        "profit = průměrný zisk pozice softsign(výstup), mse/huber = regrese cíle.",
    )  # fmt: skip
    cost = c5.number_input(
        "Náklad pozice (profit)", 0.0, 5.0, saved["cost"], 0.01,
        help="Jen u ztráty profit: penalizace velikosti pozice (dřívější min_profit).",
    )  # fmt: skip

    c1, c2, c3, c4 = st.columns(4)
    spread_pips = c1.number_input(
        "Spread pro sharpe (pips)", 0.0, 100.0, saved["spread_pips"], 0.1,
        help="Náklad za obrat u ztráty sharpe: změna pozice o 1 stojí půl spreadu, obchod tam a zpět celý spread. "
        "Model se tak učí neotáčet pozici zbytečně často. Nastav stejně jako spread v backtestu.",
    )  # fmt: skip
    stride = c2.number_input(
        "Krok vzorků (0 = horizont)", 0, 1000, saved["sample_stride"],
        help="Každá kolikátá svíčka je vzorek. 0 = horizont: cíle sousedních vzorků se nepřekrývají, takže model "
        "nevidí stejný pohyb vícekrát a méně se přeučí. 1 = všechny svíčky.",
    )  # fmt: skip
    vol_span = c3.number_input(
        "Okno volatility (svíček)", 2, 10000, saved["vol_span"],
        help="Délka EWMA okna pro odhad aktuální volatility σ_t (96 svíček M15 ≈ 1 den).",
    )  # fmt: skip
    vol_scale = c4.checkbox(
        "Škálovat pozici volatilitou", saved["vol_scale"],
        help="Pozice = signál · σ_ref / σ_t (max. 3×): v klidu větší, v divokém trhu menší. Zkrotí vliv velkých "
        "pohybů na učení. Jen u ztrát sharpe a profit.",
    )  # fmt: skip

    st.markdown("**Model**")
    c1, c2, c3, c4, c5 = st.columns(5)
    kind = c1.selectbox("Architektura", MODEL_KINDS, index=option_index(list(MODEL_KINDS), saved["kind"]))
    hidden = c2.number_input("Šířka (hidden)", 4, 4096, saved["hidden"], 8)
    layers = c3.number_input("Vrstev", 1, 12, saved["layers"])
    dropout = c4.number_input("Dropout", 0.0, 0.9, saved["dropout"], 0.05)
    heads = c5.number_input("Hlav (transformer)", 1, 16, saved["heads"])

    st.markdown("**Učení**")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    epochs = c1.number_input("Max. epoch", 1, 10000, saved["epochs"])
    batch = c2.number_input("Batch", 16, 65536, saved["batch"], 128)
    lr = c3.number_input("Learning rate", 1e-6, 1.0, saved["lr"], format="%.5f")
    wd = c4.number_input("Weight decay", 0.0, 1.0, saved["weight_decay"], format="%.5f")
    patience = c5.number_input("Patience", 1, 1000, saved["patience"], help="Epoch bez zlepšení validace do zastavení.")
    seed = c6.number_input("Seed", 0, 10**9, saved["seed"])
    c1, c2, c3 = st.columns(3)
    train_frac = c1.slider("Podíl train", 0.1, 0.9, saved["train_frac"], 0.05)
    val_frac = c2.slider("Podíl val", 0.05, 0.5, saved["val_frac"], 0.05)
    device = c3.selectbox(
        "Zařízení", devices, index=option_index(devices, saved["device"]), help="auto = GPU, pokud je k dispozici"
    )
    submitted = st.form_submit_button("Spustit trénink", type="primary")

c1, c2 = st.columns([3, 1])
c1.caption(
    "Hodnoty stačí změnit, Enter není potřeba – **Spustit trénink** převezme a uloží všechna pole formuláře. "
    f"Parametry se pamatují mezi spuštěními v `{rel(settings_path(SETTINGS))}`."
)
if c2.button("Obnovit výchozí parametry", width="stretch"):
    reset_settings(SETTINGS)
    st.rerun()

if submitted:
    save_settings(
        SETTINGS,
        {
            "symbol": symbol, "max_bars": int(max_bars), "features": list(features), "extra": extra,
            "window": int(window), "horizon": int(horizon), "target": target, "loss": loss, "cost": float(cost),
            "kind": kind, "hidden": int(hidden), "layers": int(layers), "dropout": float(dropout), "heads": int(heads),
            "epochs": int(epochs), "batch": int(batch), "lr": float(lr), "weight_decay": float(wd),
            "patience": int(patience), "seed": int(seed), "train_frac": float(train_frac), "val_frac": float(val_frac),
            "device": device, "spread_pips": float(spread_pips), "vol_scale": bool(vol_scale),
            "vol_span": int(vol_span), "sample_stride": int(stride),
        },
    )  # fmt: skip
    specs = list(features) + [s.strip() for s in extra.split(",") if s.strip()]
    cfg = TrainConfig(
        symbol_file=str(files[names.index(symbol)]), features=specs, window=int(window), horizon=int(horizon),
        target=target, loss=loss, cost=float(cost), spread_pips=float(spread_pips), vol_scale=bool(vol_scale),
        vol_span=int(vol_span), sample_stride=int(stride),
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
