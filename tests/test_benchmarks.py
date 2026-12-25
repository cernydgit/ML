import numpy as np
import pytest

from mlfx.backtest import BacktestConfig, run_backtest
from mlfx.benchmarks import BENCHMARK_INFO, MODEL, benchmark_signals, compare_strategies
from mlfx.dataset import Splits
from tests.conftest import make_bars

PIP = 1e-4


@pytest.fixture
def bars():
    rng = np.random.default_rng(7)
    return make_bars(close=1.1 + np.cumsum(rng.normal(0, 2e-4, 900)))


def test_signals_use_only_past_data(bars):
    sig = benchmark_signals(bars)
    assert set(sig) == set(BENCHMARK_INFO)
    close = bars["close"].to_numpy()
    assert np.array_equal(sig["momentum (1 svíčka)"][1:], np.sign(np.diff(close)))
    assert np.array_equal(sig["proti pohybu (1 svíčka)"], -sig["momentum (1 svíčka)"])
    # změna budoucí ceny nesmí změnit dřívější signály
    later = bars.copy()
    later.iloc[600:, later.columns.get_loc("close")] += 0.01
    for name, values in benchmark_signals(later).items():
        np.testing.assert_array_equal(values[:600], sig[name][:600], err_msg=name)


def test_random_benchmark_is_reproducible_and_respects_holding(bars):
    a = benchmark_signals(bars, mean_hold=20, seed=1)["náhodný (stejné držení)"]
    b = benchmark_signals(bars, mean_hold=20, seed=1)["náhodný (stejné držení)"]
    assert np.array_equal(a, b)
    changes = np.count_nonzero(np.diff(a))
    assert 900 / 20 / 4 < changes < 900 / 20 * 2  # průměrně ~ každých 20 svíček (polovina změn má stejný směr)


def test_compare_strategies_per_part(bars):
    splits = Splits.from_fractions(len(bars), 0.6, 0.2)
    model_signal = np.sign(np.random.default_rng(2).normal(size=len(bars))) * 0.5
    bt = BacktestConfig(spread_pips=1.0)
    cmp = compare_strategies(bars, model_signal, bt, PIP, splits)
    assert list(dict.fromkeys(cmp.index.get_level_values(0))) == ["train", "val", "test"]
    assert set(cmp.loc["test"].index) == {MODEL, *BENCHMARK_INFO}

    lo, hi = splits.bounds("test")
    part = bars.iloc[lo:hi]
    own = run_backtest(part, model_signal[lo:hi], bt, PIP).metrics.loc["all"]
    assert cmp.loc[("test", MODEL), "total_pips"] == pytest.approx(own["total_pips"])
    # buy & hold: jeden obchod od open druhé svíčky části do posledního close, minus spread
    bh = cmp.loc[("test", "buy & hold")]
    expected = (part["close"].iloc[-1] - part["open"].iloc[1]) / PIP - 1.0
    assert bh["trades"] == 1 and bh["total_pips"] == pytest.approx(expected)
