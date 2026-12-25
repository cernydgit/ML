"""Backtest obchodování podle signálu modelu a metriky po částech train / val / test.

Pravidla (rozšíření původního ``Graph.trade``):

* signál svíčky t je znám po jejím close; příkaz se provede **na open[t+1]**
  (starý kód obchodoval na close téže svíčky, ze které signál vznikl),
* |signál| > ``threshold`` určuje směr; opačný signál zavře všechny otevřené pozice,
* stejný směr přidá pozici, dokud jich není ``max_positions`` (pyramidování),
* volitelně: zavřít při slabém signálu (``exit_on_weak``) nebo po ``max_hold`` svíčkách,
* každý obchod platí ``spread`` (v pipech), na konci se vše uzavře na posledním close
  (starý kód otevřené obchody na konci ignoroval).

Režim ``sizing="proportional"`` místo toho drží pozici o velikosti signálu (např. tanh výstupu modelu
škálovaný volatilitou), omezenou na ±``max_positions``; |signál| ≤ ``threshold`` = bez pozice. Každá
změna velikosti platí půl spreadu za jednotku, takže obchod tam a zpět o velikosti 1 stojí jeden spread
jako v prahovém režimu. „Obchod“ je úsek se stejným směrem pozice; jeho pipy jsou vážené velikostí.
To přesně odpovídá tomu, co optimalizuje ztráta *sharpe*.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numba import njit

from .dataset import Splits

SIZINGS = ("proportional", "threshold")


@dataclass
class BacktestConfig:
    threshold: float = 0.1
    max_positions: int = 1
    spread_pips: float = 1.0
    exit_on_weak: bool = False
    max_hold: int = 0
    """Maximální držení pozice ve svíčkách (0 = bez limitu); jen prahový režim."""
    sizing: str = "proportional"
    """``proportional`` = velikost pozice podle signálu, ``threshold`` = celé pozice nad prahem."""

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


@njit(cache=True)
def _simulate_proportional(open_, close, signal, threshold, max_size, half_spread):
    n = open_.shape[0]
    t_entry = np.empty(n + 1, np.int64)
    t_exit = np.empty(n + 1, np.int64)
    t_dir = np.empty(n + 1, np.int64)
    p_entry = np.empty(n + 1)
    p_exit = np.empty(n + 1)
    t_pnl = np.empty(n + 1)
    n_trades = 0
    equity = np.zeros(n)
    pnl = 0.0
    cur = 0.0
    ep_start = 0.0
    ep_entry = 0
    ep_price = 0.0
    for t in range(1, n):
        s = signal[t - 1]
        target = cur
        if not np.isnan(s):
            target = 0.0 if abs(s) <= threshold else max(-max_size, min(max_size, s))
        pnl += cur * (open_[t] - close[t - 1])  # přes noc / mezeru mezi svíčkami se starou pozicí
        if np.sign(target) != np.sign(cur):
            if cur != 0.0:
                pnl -= half_spread * abs(cur)
                t_entry[n_trades] = ep_entry
                t_exit[n_trades] = t
                t_dir[n_trades] = int(np.sign(cur))
                p_entry[n_trades] = ep_price
                p_exit[n_trades] = open_[t]
                t_pnl[n_trades] = pnl - ep_start
                n_trades += 1
            if target != 0.0:
                ep_start = pnl
                pnl -= half_spread * abs(target)
                ep_entry = t
                ep_price = open_[t]
        elif target != cur:
            pnl -= half_spread * abs(target - cur)
        cur = target
        pnl += cur * (close[t] - open_[t])
        equity[t] = pnl
    last = n - 1
    if cur != 0.0 and n > 0:
        pnl -= half_spread * abs(cur)
        t_entry[n_trades] = ep_entry
        t_exit[n_trades] = last
        t_dir[n_trades] = int(np.sign(cur))
        p_entry[n_trades] = ep_price
        p_exit[n_trades] = close[last]
        t_pnl[n_trades] = pnl - ep_start
        n_trades += 1
        equity[last] = pnl
    return (
        t_entry[:n_trades], t_exit[:n_trades], t_dir[:n_trades], p_entry[:n_trades], p_exit[:n_trades],
        t_pnl[:n_trades], equity,
    )  # fmt: skip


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
    if cfg.sizing not in SIZINGS:
        raise ValueError(f"sizing musí být jeden z {SIZINGS}")
    spread = cfg.spread_pips * pip
    open_, close = df["open"].to_numpy(float), df["close"].to_numpy(float)
    sig = np.asarray(signal, dtype=float)
    if cfg.sizing == "proportional":
        te, tx, td, pe, px, pnl, eq = _simulate_proportional(
            open_, close, sig, float(cfg.threshold), float(max(int(cfg.max_positions), 1)), float(spread / 2)
        )
    else:
        te, tx, td, pe, px, eq = _simulate(
            open_, close, sig, float(cfg.threshold), max(int(cfg.max_positions), 1), float(spread),
            bool(cfg.exit_on_weak), int(cfg.max_hold),
        )  # fmt: skip
        pnl = td * (px - pe) - spread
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
            "pips": pnl / pip,
            "segment": splits.segment_of(te),
        }
    ).sort_values(["entry_idx", "exit_idx"], kind="stable", ignore_index=True)
    equity = pd.Series(eq / pip, index=df.index, name="equity_pips")
    metrics = compute_metrics(df, trades, equity, splits, pip)
    return BacktestResult(trades, equity, metrics)


def _max_streak(mask: np.ndarray) -> int:
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def _segment_metrics(trades: pd.DataFrame, equity: pd.Series, close: pd.Series, pip: float, lo: int = 0) -> dict:
    """Metriky jedné části. Procenta jsou vůči účtu bez páky: jedna pozice = nominál rovný ceně na začátku části."""
    pips = trades["pips"].to_numpy()
    wins, losses = pips[pips > 0], pips[pips < 0]
    n_bars = len(equity)
    out = dict.fromkeys(
        ["return_%", "annual_return_%", "max_drawdown_pips", "max_drawdown_%", "max_dd_days", "calmar", "sharpe",
         "sortino", "exposure_%", "buy_hold_pips"],
        np.nan,
    )  # fmt: skip
    if n_bars:
        eq = equity.to_numpy() - equity.iloc[0]
        peak = np.maximum.accumulate(eq)
        out["max_drawdown_pips"] = float(np.max(peak - eq))
        capital = 100.0 + eq * pip / float(close.iloc[0]) * 100.0  # účet v % počátečního stavu
        cap_peak = np.maximum.accumulate(capital)
        out["max_drawdown_%"] = float(np.max((cap_peak - capital) / cap_peak) * 100.0)
        out["return_%"] = float(capital[-1] - 100.0)
        # nejdelší drawdown: od posledního maxima do návratu nad něj (nebo do konce části)
        times = equity.index.as_unit("s").asi8
        last_peak = np.maximum.accumulate(np.where(eq >= peak, np.arange(n_bars), 0))
        out["max_dd_days"] = float(np.max(times - times[last_peak]) / 86400.0)
        years = (times[-1] - times[0]) / (365.25 * 86400.0)
        if years > 0:
            out["annual_return_%"] = out["return_%"] / years
            if out["max_drawdown_%"] > 0:
                out["calmar"] = out["annual_return_%"] / out["max_drawdown_%"]
        daily = pd.Series(capital, index=equity.index).groupby(equity.index.normalize()).last().diff().dropna()
        if len(daily) > 2:
            if daily.std() > 0:
                out["sharpe"] = float(daily.mean() / daily.std() * np.sqrt(260))
            downside = np.sqrt(np.mean(np.minimum(daily.to_numpy(), 0.0) ** 2))
            if downside > 0:
                out["sortino"] = float(daily.mean() / downside * np.sqrt(260))
        held = np.zeros(n_bars, bool)
        for e, x in zip(trades["entry_idx"].to_numpy() - lo, trades["exit_idx"].to_numpy() - lo, strict=True):
            held[max(e, 0) : max(min(x, n_bars), 0)] = True
        out["exposure_%"] = float(100.0 * held.mean())
        out["buy_hold_pips"] = float((close.iloc[-1] - close.iloc[0]) / pip)
    avg_win = float(wins.mean()) if len(wins) else np.nan
    avg_loss = float(losses.mean()) if len(losses) else np.nan
    return {
        "trades": int(len(pips)),
        "total_pips": float(pips.sum()),
        "avg_pips": float(pips.mean()) if len(pips) else np.nan,
        "win_rate_%": float(100 * len(wins) / len(pips)) if len(pips) else np.nan,
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else np.nan,
        "avg_win_pips": avg_win,
        "avg_loss_pips": avg_loss,
        "payoff": avg_win / -avg_loss if len(wins) and len(losses) else np.nan,
        "max_loss_streak": _max_streak(pips < 0),
        "avg_hold_bars": float((trades["exit_idx"] - trades["entry_idx"]).mean()) if len(pips) else np.nan,
        "return_%": out["return_%"],
        "annual_return_%": out["annual_return_%"],
        "max_drawdown_pips": out["max_drawdown_pips"],
        "max_drawdown_%": out["max_drawdown_%"],
        "max_dd_days": out["max_dd_days"],
        "recovery_factor": float(pips.sum() / out["max_drawdown_pips"]) if out["max_drawdown_pips"] > 0 else np.nan,
        "calmar": out["calmar"],
        "sharpe": out["sharpe"],
        "sortino": out["sortino"],
        "exposure_%": out["exposure_%"],
        "long_%": float(100 * (trades["direction"] > 0).mean()) if len(pips) else np.nan,
        "buy_hold_pips": out["buy_hold_pips"],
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
            trades[trades["segment"] == part], equity.iloc[lo:hi], df["close"].iloc[lo:hi], pip, lo
        )
    rows["all"] = _segment_metrics(trades, equity, df["close"], pip)
    return pd.DataFrame(rows).T
