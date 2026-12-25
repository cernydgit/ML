"""Tři kroky pipeline jako funkce: generování dat, trénink, backtest.

Používají je webové stránky v ``app/`` i příkazová řádka ``mlfx`` (``cli.py``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import BacktestConfig, BacktestResult, run_backtest
from .benchmarks import compare_strategies
from .charts import PALETTE, SEGMENT_COLORS, Pane, Series, price_chart_html
from .dataset import Splits
from .features import jma_of
from .generator import GeneratorConfig, generate_ohlcv
from .mt4 import infer_digits, parse_symbol_filename, pip_size, read_mt4_csv, write_mt4_csv
from .paths import models_dir, symbols_dir
from .training import EpochStats, TrainConfig, TrainResult, load_model, predict_signal, save_model, train

# ------------------------------------------------------------------------------------ 1. data


def generate_symbol(cfg: GeneratorConfig, symbol: str = "SYNTH", out_dir: str | Path | None = None):
    """Vygeneruje data a uloží je jako ``<symbol><timeframe>.csv`` v MT4 formátu."""
    df = generate_ohlcv(cfg)
    path = Path(out_dir or symbols_dir()) / f"{_safe(symbol)}{cfg.timeframe_minutes}.csv"
    write_mt4_csv(df, path, digits=cfg.digits)
    return path, df


def jma_overlays(df: pd.DataFrame, periods: list[int], phase: float = 0.0, digits: int = 5) -> list[Series]:
    close = df["close"].to_numpy(float)
    return [
        Series(f"JMA {p}", jma_of(close, p, phase), PALETTE[i % len(PALETTE)], decimals=digits)
        for i, p in enumerate(periods)
    ]


def symbol_chart_html(df: pd.DataFrame, jma_periods=(5, 50, 500), jma_phase: float = 0.0, title: str = "") -> str:
    digits = infer_digits(df["close"])
    vol = Series("volume", df["volume"].to_numpy(float), "#94a3b8", "histogram", decimals=0)
    volume = Pane("Tick volume", [vol], 90)
    return price_chart_html(
        df,
        overlays=jma_overlays(df, list(jma_periods), jma_phase, digits),
        panes=[volume],
        digits=digits,
        title=title,
    )


def describe_bars(df: pd.DataFrame) -> dict:
    lr = np.log(df["close"]).diff().dropna()
    per_year = len(df) / max((df.index[-1] - df.index[0]).days / 365.25, 1e-9)
    return {
        "svíček": len(df),
        "od": str(df.index[0]),
        "do": str(df.index[-1]),
        "roky": round((df.index[-1] - df.index[0]).days / 365.25, 2),
        "min": float(df["low"].min()),
        "max": float(df["high"].max()),
        "roční volatilita %": round(float(lr.std() * np.sqrt(per_year)) * 100, 2),
    }


# ------------------------------------------------------------------------------------ 2. trénink


def default_model_name(cfg: TrainConfig) -> str:
    symbol, tf = parse_symbol_filename(cfg.symbol_file)
    return f"{datetime.now():%Y%m%d-%H%M%S}_{symbol}{tf or ''}_{cfg.model.kind}"


def train_and_save(
    cfg: TrainConfig,
    name: str | None = None,
    on_epoch: Callable[[EpochStats], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    out_dir: str | Path | None = None,
) -> TrainResult:
    result = train(cfg, on_epoch=on_epoch, should_stop=should_stop)
    save_model(result, Path(out_dir or models_dir()) / _safe(name or default_model_name(cfg)))
    return result


# ------------------------------------------------------------------------------------ 3. backtest


@dataclass
class BacktestRun:
    df: pd.DataFrame
    signal: np.ndarray
    result: BacktestResult
    meta: dict
    splits: Splits
    pip: float
    digits: int
    bt: BacktestConfig
    comparison: pd.DataFrame | None = None
    """Model vs. srovnávací strategie po částech (viz ``mlfx.benchmarks.compare_strategies``)."""


def backtest_model(
    model_dir: str | Path,
    bt: BacktestConfig,
    symbol_file: str | Path | None = None,
    device: str = "auto",
) -> BacktestRun:
    """Aplikuje model na data, na kterých se učil (train + val) i na out-of-sample test.

    Bez ``symbol_file`` se použije soubor a rozsah svíček z tréninku; hranice částí se
    převezmou z modelu. U jiného souboru je celý soubor brán jako out-of-sample „test“.
    """
    model, meta = load_model(model_dir, device)
    cfg = TrainConfig.from_dict(meta["config"])
    own_data = symbol_file is None or Path(symbol_file).resolve() == Path(cfg.symbol_file).resolve()
    df = read_mt4_csv(symbol_file or cfg.symbol_file)
    if own_data:
        if cfg.max_bars and cfg.max_bars < len(df):
            df = df.iloc[-cfg.max_bars :]
        times = meta["split_times"]
        if str(df.index[0]) != times["start"] or str(df.index[-1]) != times["end"]:
            raise ValueError("Data symbolu se od tréninku změnila – hranice train/val/test by neseděly.")
        splits = Splits(**meta["splits"])
    else:
        splits = Splits(len(df), 0, 0)
    digits = infer_digits(df["close"])
    pip = pip_size(digits)
    signal = predict_signal(model, meta, df)
    result = run_backtest(df, signal, bt, pip, splits)
    comparison = compare_strategies(df, signal, bt, pip, splits)
    return BacktestRun(df, signal, result, meta, splits, pip, digits, bt, comparison)


def backtest_chart_html(run: BacktestRun, jma_periods=(5, 50, 500), title: str = "") -> str:
    df, splits = run.df, run.splits
    eq = run.result.equity_pips.to_numpy()
    eq_series = []
    for part in ("train", "val", "test"):
        lo, hi = splits.bounds(part)
        if hi <= lo:
            continue
        values = np.full(len(df), np.nan)
        values[lo : min(hi + 1, len(df))] = eq[lo : min(hi + 1, len(df))]
        eq_series.append(Series(f"equity {part}", values, SEGMENT_COLORS[part], decimals=1))
    thr = run.bt.threshold
    signal_pane = Pane(
        "Signál",
        [Series("signál", run.signal, "#64748b", "histogram", decimals=3)],
        110,
        price_lines=[thr, -thr] if thr > 0 else [],
    )
    labels = {"train": "TRAIN (in-sample)", "val": "VAL (validace)", "test": "TEST (out of sample)"}
    segments = [(*splits.bounds(part), labels[part], SEGMENT_COLORS[part]) for part in ("train", "val", "test")]
    return price_chart_html(
        df,
        overlays=jma_overlays(df, list(jma_periods), 0.0, run.digits),
        panes=[Pane("Equity (pips)", eq_series, 150), signal_pane],
        trades=run.result.trades,
        segments=segments,
        digits=run.digits,
        title=title,
    )


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "unnamed"
