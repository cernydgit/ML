"""Krok 1 – vygeneruje syntetická data ve formátu MetaTraderu 4 a zobrazí je s JMA.

Spuštění samostatně:  uv run streamlit run app/pages/1_generate.py
"""

from datetime import date

import pandas as pd
import streamlit as st

from mlfx.generator import GeneratorConfig
from mlfx.paths import list_symbol_files, symbols_dir
from mlfx.pipeline import describe_bars, generate_symbol, symbol_chart_html
from mlfx.settings import load_settings, reset_settings, save_settings, settings_path
from mlfx.ui import default_symbol_index, load_bars, page_setup, parse_int_list, rel, show_chart

page_setup("Generování dat", "🧪")
st.title("1 · Generování dat")
st.caption(
    "Syntetické svíčky ve stejném CSV formátu jako export z MetaTraderu 4 "
    f"(`2018.08.30,14:15,O,H,L,C,volume`). Soubory se ukládají do `{rel(symbols_dir())}`."
)

# Parametry se pamatují mezi spuštěními v settings/generate.json (uloží se při generování).
SETTINGS = "generate"
TIMEFRAMES = [1, 5, 15, 30, 60, 240, 1440]
saved = load_settings(
    SETTINGS,
    {**GeneratorConfig().to_dict(), "symbol": "SYNTH", "jma_periods": "5, 50, 500", "jma_phase": 0},
    nullable={"seed"},
)
defaults = GeneratorConfig.from_dict(saved)

# Skryje nápovědu „Press Enter to submit form“: Enter by rovnou spustil generování a k uložení hodnot není potřeba.
st.html("<style>[data-testid='InputInstructions'] { display: none; }</style>")

with st.form("generate"):
    c1, c2, c3, c4 = st.columns(4)
    symbol = c1.text_input("Symbol", saved["symbol"], help="Název souboru bude <symbol><timeframe>.csv")
    start = c2.date_input(
        "Začátek", date.fromisoformat(defaults.start),
        help="Datum první svíčky. Svíčky se tvoří jen v obchodní dny Po 00:00 – Pá 23:59 (čas brokera, "
        "jako u MT4); víkendy chybí.",
    )  # fmt: skip
    years = c3.number_input(
        "Délka (roky)", 0.1, 30.0, defaults.years, 0.5,
        help="Jak dlouhé období se vygeneruje. 5 let M15 ≈ 125 000 svíček.",
    )  # fmt: skip
    tf_index = TIMEFRAMES.index(defaults.timeframe_minutes) if defaults.timeframe_minutes in TIMEFRAMES else 2
    timeframe = c4.selectbox(
        "Timeframe (min)", TIMEFRAMES, index=tf_index,
        help="Délka jedné svíčky v minutách (15 = M15, 60 = H1, 1440 = D1). Volatilita svíčky se podle "
        "toho přepočítá, aby roční volatilita zůstala stejná.",
    )  # fmt: skip

    c1, c2, c3, c4 = st.columns(4)
    start_price = c1.number_input(
        "Počáteční cena", 0.0001, 100000.0, defaults.start_price, format="%.5f",
        help="Open první svíčky. Dál se cena vyvíjí náhodně (log-cena, takže nikdy neklesne pod nulu).",
    )  # fmt: skip
    digits = c2.number_input(
        "Desetinná místa", 0, 6, defaults.digits,
        help="Na kolik desetinných míst se ceny zaokrouhlí (EURUSD 5, USDJPY 3, indexy 1–2). Určuje "
        "i velikost pipu pro spread v backtestu.",
    )  # fmt: skip
    vol = c3.number_input(
        "Roční volatilita %", 0.01, 200.0, defaults.annual_volatility * 100, 0.5,
        help="Směrodatná odchylka ročního log-výnosu, tj. o kolik % se cena za rok typicky pohne (±1σ). "
        "Na svíčku se přepočítá dělením √(počet svíček za rok): 7,5 % na M15 ≈ 0,047 % ≈ 5 pipů. "
        "Orientačně: EURUSD 6–9 %, GBPJPY 10–12 %, akciové indexy 15–20 %, zlato 15 %, krypto 50–80 %.",
    )  # fmt: skip
    seed = c4.number_input(
        "Seed (−1 = náhodný)", -1, 10**9, -1 if defaults.seed is None else defaults.seed,
        help="Počáteční hodnota generátoru náhodných čísel. Stejný seed a parametry dají vždy stejná data; "
        "−1 = pokaždé jiná.",
    )  # fmt: skip

    with st.expander("Model trhu – trendy, volatilita, sezónnost"):
        c1, c2, c3 = st.columns(3)
        trend_strength = c1.number_input(
            "Síla trendu", 0.0, 2.0, defaults.trend_strength, 0.01,
            help="Drift trendového režimu jako násobek odchylky svíčky. 0 = čistá náhodná procházka "
            "(model by neměl nic najít).",
        )  # fmt: skip
        trend_min = c2.number_input(
            "Min. délka trendu (svíček)", 1, 1_000_000, int(defaults.trend_min_bars), 10,
            help="Nejkratší trendový režim. Cena se skládá z úseků s konstantním driftem (nahoru/dolů, "
            "náhodná síla); délka každého úseku je rovnoměrně náhodná mezi min. a max.",
        )  # fmt: skip
        trend_max = c3.number_input(
            "Max. délka trendu (svíček)", 1, 1_000_000, int(defaults.trend_max_bars), 10,
            help="Nejdelší trendový režim. Musí být ≥ min. délce; min = max dá úseky pevné délky.",
        )  # fmt: skip
        c1, c2, c3 = st.columns(3)
        persistence = c1.slider(
            "Shlukování volatility (persistence)", 0.0, 0.999, defaults.vol_persistence, 0.001,
            help="Jak dlouho přetrvávají klidná a divoká období (autokorelace log-volatility mezi svíčkami). "
            "0 = volatilita se mění svíčku od svíčky nezávisle, 0,995 ≈ období trvají stovky svíček.",
        )  # fmt: skip
        vov = c2.number_input(
            "Volatilita volatility", 0.0, 1.0, defaults.vol_of_vol, 0.01,
            help="Jak silně volatilita kolísá (šok log-volatility za svíčku). 0 = konstantní volatilita; "
            "vyšší = výraznější rozdíl mezi klidnými a divokými obdobími. Průměrná volatilita zůstává "
            "rovna roční volatilitě výše. Pozor: s persistencí blízko 1 se účinek mnohonásobně sčítá "
            "(kolísání ≈ volatilita volatility / √(1 − persistence²)); omezeno na 20× nahoru i dolů.",
        )  # fmt: skip
        gap = c3.number_input(
            "Víkendový gap (σ svíčky)", 0.0, 50.0, defaults.weekend_gap_sigma, 0.5,
            help="Typická velikost skoku ceny mezi pátečním close a pondělním open v násobcích odchylky "
            "jedné svíčky. 0 = bez gapů.",
        )  # fmt: skip
        c1, c2, c3 = st.columns(3)
        seasonal = c1.checkbox(
            "Denní sezónnost (Asie/Londýn/NY)", defaults.intraday_seasonality,
            help="Volatilita a tick volume se mění podle hodiny dne podle profilu změřeného na reálném "
            "EURUSD: klidná asijská noc, živý Londýn a otevření New Yorku.",
        )  # fmt: skip
        holidays = c2.checkbox(
            "Vynechat 25. 12. a 1. 1.", defaults.skip_holidays,
            help="Na Vánoce a Nový rok se jako u brokerů neobchoduje, takže tyto dny v datech chybí.",
        )  # fmt: skip

    submitted = st.form_submit_button("Vygenerovat a uložit", type="primary")

c1, c2 = st.columns([3, 1])
c1.caption(
    "Hodnoty stačí přepsat, Enter není potřeba – tlačítko **Vygenerovat a uložit** převezme a uloží všechna pole "
    "formuláře. Desetinná čísla piš s tečkou (0.5), čárku prohlížeč zahodí. "
    f"Parametry se pamatují mezi spuštěními v `{rel(settings_path(SETTINGS))}`."
)
if c2.button("Obnovit výchozí parametry", width="stretch"):
    reset_settings(SETTINGS)
    st.rerun()

if submitted and trend_max < trend_min:
    st.error("Max. délka trendu musí být větší nebo rovna min. délce.")
    submitted = False

if submitted:
    cfg = GeneratorConfig(
        start=str(start), years=float(years), timeframe_minutes=int(timeframe), start_price=float(start_price),
        digits=int(digits), annual_volatility=vol / 100, vol_persistence=float(persistence), vol_of_vol=float(vov),
        trend_min_bars=int(trend_min), trend_max_bars=int(trend_max), trend_strength=float(trend_strength),
        intraday_seasonality=seasonal,
        weekend_gap_sigma=float(gap), skip_holidays=holidays, seed=None if seed < 0 else int(seed),
    )  # fmt: skip
    saved = {**saved, **cfg.to_dict(), "symbol": symbol}
    save_settings(SETTINGS, saved)
    with st.spinner("Generuji…"):
        path, _ = generate_symbol(cfg, symbol)
    st.session_state["gen_file"] = str(path)
    st.success(f"Uloženo do `{rel(path)}`")

st.divider()
files = list_symbol_files()
if not files:
    st.info("Zatím tu nejsou žádná data – vygeneruj je formulářem výše.")
    st.stop()

current = st.session_state.get("gen_file")
names = [rel(f) for f in files]
index = default_symbol_index(names, current)
c1, c2, c3 = st.columns([3, 2, 1])
chosen = c1.selectbox("Zobrazit soubor", names, index=index, help="Můžeš zobrazit i reálná data z MetaTraderu.")
jma_text = c2.text_input(
    "JMA periody v grafu", saved["jma_periods"],
    help="Periody klouzavých průměrů JMA (Jurik) zobrazených v grafu, oddělené čárkou.",
)  # fmt: skip
jma_phase = c3.number_input(
    "JMA fáze", -100, 100, saved["jma_phase"],
    help="Fáze JMA: záporná = hladší a pomalejší, kladná = rychlejší s možným překmitem, 0 = vyvážené.",
)  # fmt: skip
if (jma_text, jma_phase) != (saved["jma_periods"], saved["jma_phase"]):
    saved = {**saved, "jma_periods": jma_text, "jma_phase": int(jma_phase)}
    save_settings(SETTINGS, saved)
path = files[names.index(chosen)]

try:
    periods = parse_int_list(jma_text)
except ValueError as exc:
    st.error(f"JMA periody: {exc}")
    st.stop()

df = load_bars(path)
st.dataframe(pd.DataFrame([describe_bars(df)]), hide_index=True, width="stretch")
with st.spinner(f"Počítám JMA a připravuji graf ({len(df):,} svíček)…"):
    html = symbol_chart_html(df, periods, jma_phase, title=path.name)
show_chart(html, height=520 + 90, download_name=f"{path.stem}.html")
with st.expander("Ukázka CSV (prvních 5 řádků)"):
    st.code("".join(path.open(encoding="utf-8").readlines()[:5]), language="text")
