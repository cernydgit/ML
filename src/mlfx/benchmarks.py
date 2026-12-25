"""Jednoduché srovnávací strategie pro backtest: co by udělal „hloupý“ obchodník na stejných datech.

Model má smysl jen tehdy, když porazí tyto strategie po započtení stejných nákladů (spread) a pravidel
(práh, pyramidování, max. držení). Všechny signály vznikají jen z dat do close svíčky t a obchodují se
na open t+1, stejně jako signál modelu.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import BacktestConfig, run_backtest
from .dataset import Splits
from .features import jma_of

MODEL = "model"
BENCHMARK_INFO = {
    "buy & hold": "Celou dobu long (nákup na začátku části, prodej na konci).",
    "náhodný (stejné držení)": "Náhodný směr; směr se mění náhodně s průměrnou dobou držení jako u modelu. "
    "Ukazuje, kolik stojí obchodování bez jakékoli výhody.",
    "momentum (1 svíčka)": "Ve směru poslední svíčky: po růstu long, po poklesu short.",
    "proti pohybu (1 svíčka)": "Proti poslední svíčce (mean reversion): po růstu short, po poklesu long.",
    "trend JMA 50": "Long nad JMA 50, short pod ní.",
}
COMPARE_COLUMNS = ["trades", "total_pips", "return_%", "profit_factor", "win_rate_%", "max_drawdown_%", "sharpe"]


def _random_regimes(n: int, mean_hold: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    pos = 0
    while pos < n:
        length = int(rng.geometric(1.0 / max(mean_hold, 1.0)))
        out[pos : pos + length] = rng.choice([-1.0, 1.0])
        pos += length
    return out


def benchmark_signals(df: pd.DataFrame, mean_hold: float = 10.0, seed: int = 0) -> dict[str, np.ndarray]:
    """Signály srovnávacích strategií (±1, 0 = beze změny) se stejnou délkou jako ``df``."""
    close = df["close"].to_numpy(float)
    move = np.sign(np.diff(close, prepend=close[0]))
    trend = np.sign(close - jma_of(close, 50))
    return {
        "buy & hold": np.ones(len(df)),
        "náhodný (stejné držení)": _random_regimes(len(df), mean_hold, seed),
        "momentum (1 svíčka)": move,
        "proti pohybu (1 svíčka)": -move,
        "trend JMA 50": trend,
    }


def compare_strategies(
    df: pd.DataFrame, model_signal: np.ndarray, bt: BacktestConfig, pip: float, splits: Splits, seed: int = 0
) -> pd.DataFrame:
    """Metriky modelu a srovnávacích strategií po částech.

    Každá část se simuluje samostatně (pozice se na jejím konci zavřou), aby se buy & hold i ostatní
    strategie daly porovnat ve val a testu. Výsledek má MultiIndex (část, strategie).
    """
    full = run_backtest(df, model_signal, bt, pip)
    hold = full.trades["exit_idx"] - full.trades["entry_idx"]
    mean_hold = float(hold.mean()) if len(hold) else 10.0
    # benchmarkové signály mají |s| = 1, takže je práh pro model (např. 0.1) nevyřadí
    strategies = {MODEL: np.asarray(model_signal, dtype=float), **benchmark_signals(df, mean_hold, seed)}
    rows = {}
    parts = [p for p in ("train", "val", "test") if splits.bounds(p)[1] > splits.bounds(p)[0]]
    for part in parts:
        lo, hi = splits.bounds(part)
        part_df = df.iloc[lo:hi]
        if len(part_df) < 2:
            continue
        for name, signal in strategies.items():
            metrics = run_backtest(part_df, signal[lo:hi], bt, pip).metrics
            rows[(part, name)] = metrics.loc["all", COMPARE_COLUMNS]
    out = pd.DataFrame(rows).T
    out.index.names = ["část", "strategie"]
    return out
