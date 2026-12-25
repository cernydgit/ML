"""Backtest obchodování podle signálu modelu a metriky po částech train / val / test.

Pravidla (rozšíření původního ``Graph.trade``):

* signál svíčky t je znám po jejím close; příkaz se provede **na open[t+1]**
  (starý kód obchodoval na close téže svíčky, ze které signál vznikl),
* |signál| > ``threshold`` určuje směr; opačný signál zavře všechny otevřené pozice,
* stejný směr přidá pozici, dokud jich není ``max_positions`` (pyramidování),
* volitelně: zavřít při slabém signálu (``exit_on_weak``) nebo po ``max_hold`` svíčkách,
* každý obchod platí ``spread`` (v pipech), na konci se vše uzavře na posledním close
  (starý kód otevřené obchody na konci ignoroval).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numba import njit

from .dataset import Splits


@dataclass
class BacktestConfig:
    threshold: float = 0.1
    max_positions: int = 1
    spread_pips: float = 1.0
    exit_on_weak: bool = False
    max_hold: int = 0
    """Maximální držení pozice ve svíčkách (0 = bez limitu)."""

    def to_dict(self) -> dict:
        return asdict(self)


@njit(cache=True)
def _simulate(open_, close, signal, threshold, max_positions, spread, exit_on_weak, max_hold):
    n = open_.shape[0]
    cap = n * max_positions + 1
    t_entry = np.empty(cap, np.int64)
    t_exit = np.empty(cap, np.int64)
    t_dir = np.empty(cap, np.int64)
    p_entry = np.empty(cap)
    p_exit = np.empty(cap)
    n_trades = 0

    o_entry = np.empty(max_positions, np.int64)
    o_price = np.empty(max_positions)
    o_dir = 0
    n_open = 0
    realized = 0.0
    equity = np.zeros(n)

    for t in range(1, n):
        s = signal[t - 1]
        price = open_[t]
        if not np.isnan(s):
            d = 0
            if s > threshold:
                d = 1
            elif s < -threshold:
                d = -1
            if n_open > 0 and ((d != 0 and d != o_dir) or (d == 0 and exit_on_weak)):
                for k in range(n_open):
                    t_entry[n_trades] = o_entry[k]
                    t_exit[n_trades] = t
                    t_dir[n_trades] = o_dir
                    p_entry[n_trades] = o_price[k]
                    p_exit[n_trades] = price
                    realized += o_dir * (price - o_price[k]) - spread
                    n_trades += 1
                n_open = 0
            if d != 0 and n_open < max_positions:
                o_entry[n_open] = t
                o_price[n_open] = price
                o_dir = d
                n_open += 1
        if max_hold > 0 and n_open > 0:
            keep = 0
            for k in range(n_open):
                if t - o_entry[k] >= max_hold:
                    t_entry[n_trades] = o_entry[k]
                    t_exit[n_trades] = t
                    t_dir[n_trades] = o_dir
                    p_entry[n_trades] = o_price[k]
                    p_exit[n_trades] = price
                    realized += o_dir * (price - o_price[k]) - spread
                    n_trades += 1
                else:
                    o_entry[keep] = o_entry[k]
                    o_price[keep] = o_price[k]
                    keep += 1
            n_open = keep
        floating = 0.0
        for k in range(n_open):
            floating += o_dir * (close[t] - o_price[k])
        equity[t] = realized + floating

    last = n - 1
    for k in range(n_open):
        t_entry[n_trades] = o_entry[k]
        t_exit[n_trades] = last
        t_dir[n_trades] = o_dir
        p_entry[n_trades] = o_price[k]
        p_exit[n_trades] = close[last]
        realized += o_dir * (close[last] - o_price[k]) - spread
        n_trades += 1
    if n > 0:
        equity[last] = realized
    return (t_entry[:n_trades], t_exit[:n_trades], t_dir[:n_trades], p_entry[:n_trades], p_exit[:n_trades], equity)


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    """Sloupce: entry_time, exit_time, entry_idx, exit_idx, direction, entry_price, exit_price, pips, segment."""
    equity_pips: pd.Series
    metrics: pd.DataFrame
    """Řádky: train / val / test / all."""


def run_backtest(
    df: pd.DataFrame,
    signal: np.ndarray,
    cfg: BacktestConfig,
    pip: float,
    splits: Splits | None = None,
) -> BacktestResult:
    if len(signal) != len(df):
        raise ValueError("Signál musí mít stejnou délku jako data.")
    spread = cfg.spread_pips * pip
    te, tx, td, pe, px, eq = _simulate(
        df["open"].to_numpy(float),
        df["close"].to_numpy(float),
        np.asarray(signal, dtype=float),
        float(cfg.threshold),
        max(int(cfg.max_positions), 1),
        float(spread),
        bool(cfg.exit_on_weak),
        int(cfg.max_hold),
    )
    splits = splits or Splits(len(df), len(df), len(df))
    trades = pd.DataFrame(
        {
            "entry_time": df.index[te],
            "exit_time": df.index[tx],
            "entry_idx": te,
            "exit_idx": tx,
            "direction": td,
            "entry_price": pe,
            "exit_price": px,
            "pips": (td * (px - pe) - spread) / pip,
            "segment": splits.segment_of(te),
        }
    ).sort_values(["entry_idx", "exit_idx"], kind="stable", ignore_index=True)
    equity = pd.Series(eq / pip, index=df.index, name="equity_pips")
    metrics = compute_metrics(df, trades, equity, splits, pip)
    return BacktestResult(trades, equity, metrics)


def _segment_metrics(trades: pd.DataFrame, equity: pd.Series, close: pd.Series, pip: float) -> dict:
    pips = trades["pips"].to_numpy()
    wins, losses = pips[pips > 0], pips[pips < 0]
    eq = equity.to_numpy()
    if len(eq):
        eq = eq - eq[0]
        drawdown = float(np.max(np.maximum.accumulate(eq) - eq))
        daily = equity.groupby(equity.index.normalize()).last().diff().dropna()
        sharpe = float(daily.mean() / daily.std() * np.sqrt(260)) if len(daily) > 2 and daily.std() > 0 else np.nan
        buy_hold = float((close.iloc[-1] - close.iloc[0]) / pip)
    else:
        drawdown, sharpe, buy_hold = np.nan, np.nan, np.nan
    return {
        "trades": int(len(pips)),
        "total_pips": float(pips.sum()),
        "avg_pips": float(pips.mean()) if len(pips) else np.nan,
        "win_rate_%": float(100 * len(wins) / len(pips)) if len(pips) else np.nan,
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else np.nan,
        "max_drawdown_pips": drawdown,
        "sharpe": sharpe,
        "long_%": float(100 * (trades["direction"] > 0).mean()) if len(pips) else np.nan,
        "buy_hold_pips": buy_hold,
    }


def compute_metrics(
    df: pd.DataFrame, trades: pd.DataFrame, equity: pd.Series, splits: Splits, pip: float
) -> pd.DataFrame:
    rows = {}
    for part in ("train", "val", "test"):
        lo, hi = splits.bounds(part)
        if hi <= lo:
            continue
        rows[part] = _segment_metrics(
            trades[trades["segment"] == part], equity.iloc[lo:hi], df["close"].iloc[lo:hi], pip
        )
    rows["all"] = _segment_metrics(trades, equity, df["close"], pip)
    return pd.DataFrame(rows).T
