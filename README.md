# mlfx – predikce směru trhu z MT4 dat

Pokusy s neuronovými sítěmi, které z historie cen (formát MetaTrader 4) odhadují směr trhu
a obchodují podle toho. Pipeline má tři kroky a každý má vlastní webovou stránku
(Streamlit) i příkaz v CLI:

| krok | stránka | CLI |
|---|---|---|
| 1. vygenerovat syntetická data ve formátu MT4 a zobrazit je s JMA 5 / 50 / 500 | `app/pages/1_generate.py` | `mlfx generate` |
| 2. natrénovat model na zvolených featurách, živá křivka učení | `app/pages/2_train.py` | `mlfx train` |
| 3. backtest uloženého modelu na train / val / out-of-sample test | `app/pages/3_backtest.py` | `mlfx backtest` |

## Instalace a spuštění

**Nejjednodušší:** dvojklik na `start.bat`. Skript sám doinstaluje
[uv](https://docs.astral.sh/uv/), připraví `.venv` (Python 3.12, PyTorch…), spustí aplikaci
a otevře prohlížeč na http://localhost:8501. Když už aplikace běží, jen otevře prohlížeč.
`start.bat --setup` jen připraví prostředí.

Ručně: potřebuješ [uv](https://docs.astral.sh/uv/). Python 3.12 i PyTorch s CUDA si stáhne sám
(na Windows a Linuxu wheel `cu128`; bez GPU poběží vše na CPU).

```powershell
uv sync
uv run streamlit run app/Home.py
```

Jednotlivou stránku jde spustit i samostatně, např. `uv run streamlit run app/pages/1_generate.py`.

Totéž z příkazové řádky (každý krok uloží HTML report do `reports/`):

```powershell
uv run mlfx generate --years 5
uv run mlfx train data/symbols/SYNTH15.csv --model mlp --epochs 40 --name muj_model
uv run mlfx backtest models/muj_model --threshold 0.1 --spread 1
```

Testy a lint:

```powershell
uv run pytest            # unit + integrační (včetně Streamlit stránek přes AppTest)
uv run pytest -m "not integration"
uv run ruff check .
```

## Struktura

```
app/                    Streamlit UI (Home.py + pages/1_generate, 2_train, 3_backtest)
src/mlfx/
  mt4.py                čtení/zápis MT4 CSV (2018.08.30,14:15,O,H,L,C,volume)
  generator.py          syntetický forex: obchodní kalendář, trendové režimy, shlukování
                        volatility, denní sezónnost, víkendové gapy, tick volume
  jma.py                Jurik MA (port MQL4 přes numba, shodný s původním ta2.py)
  features.py           featury podle textové specifikace: ret, range, jma:P, jma_slope:P,
                        jmacd:SLOW:FAST, rsi:P, hour
  dataset.py            cíle (return / swing), chronologický split, standardizace, okna
  models.py             PyTorch MLP / LSTM / Transformer, ztráta softsign-profit, MSE, Huber
  training.py           trénink s early stoppingem na validaci, uložení/načtení, predikce
  backtest.py           simulace obchodů (numba) a metriky po částech
  charts.py             TradingView Lightweight Charts (svíčky, JMA, obchody, equity), Plotly
  pipeline.py           tři kroky jako funkce pro UI i CLI
  cli.py                příkaz `mlfx`
data/symbols/           CSV ve formátu MT4 (reálná data + vygenerovaná SYNTH*)
models/                 uložené modely (model.pt + meta.json), mimo git
reports/                HTML reporty z CLI, mimo git
tests/                  pytest; tests/reference = původní ta2.jma jako reference
```

## Jak to funguje

* **Featury** jsou stacionární (log-poměr vůči ceně, sklon, oscilátor), standardizace se
  fituje jen na trénovací části.
* **Cíl** `return` = log výnos za `horizon` svíček; `swing` = původní „difference“
  (max + min − 2·close) přes stejné okno.
* **Ztráta `profit`**: výstup sítě projde `softsign` → pozice v (−1, 1);
  ztráta = −mean(cíl·pozice − cost·|pozice|). Síť tedy přímo maximalizuje zisk a `cost`
  (dřív `min_profit`) penalizuje obchodování.
* **Rozdělení dat** je chronologické: train (učení) → val (early stopping, výběr
  nejlepší epochy) → test (out of sample, při tréninku se vůbec nepoužije). Vzorek patří
  do části jen tehdy, když i jeho cíl leží v této části.
* **Backtest**: signál svíčky t se zná po jejím close, obchod se provede na open svíčky
  t+1. Opačný signál zavírá pozice, stejný přidává až do `max_positions`, spread se platí
  za každý obchod a na konci se vše uzavře.

## Co se opravilo oproti původní verzi

* Testovací množina byla zároveň v trénovacích datech (`train_test_split_tail` vracel
  všechna data) a early stopping běžel na stejných datech jako „validace“ v `CML.py`.
* Min-max škálování ceny a indikátorů přes celou řadu (viděl budoucnost).
* `pd.read_csv` bez `header=None` zahodil první svíčku, datum se ignorovalo; natvrdo
  zadaná cesta `C:/!Code/ML/Symbols/`.
* `trade()`: špatný konec intervalu pro `length=0`, obchod na close téže svíčky, ze které
  vznikl signál, otevřené pozice se na konci nezapočítaly.
* `evaluate_rnn` posouval predikci o 2 svíčky jinak než DNN verze.
* Nefunkční metody (`get_last_signal`, `plot_trades`, `load_and_evaluate`, `show_result`).
* JMA v čistém Pythonu → numba (125 tis. svíček za ~25 ms, rozdíl proti originálu ≤ 1e-15).
* Keras/TF 2.x (Python 3.7) → PyTorch 2, Python 3.12, uv, testy.
