import json
import re

import numpy as np
import pandas as pd
import pytest
import torch

from mlfx.backtest import BacktestConfig, _segment_metrics, run_backtest
from mlfx.charts import Pane, Series, learning_curve_figure, price_chart_html
from mlfx.dataset import Splits
from mlfx.models import MODEL_KINDS, ModelConfig, build_model, compute_loss, output_to_signal, softsign_profit_loss
from tests.conftest import make_bars

# ------------------------------------------------------------------------------------- modely


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_models_forward_and_backward(kind):
    torch.manual_seed(0)
    model = build_model(16, 5, ModelConfig(kind=kind, hidden=16, layers=2, heads=4))
    x = torch.randn(8, 16, 5)
    out = model(x)
    assert out.shape == (8,)
    loss = compute_loss(out, torch.randn(8), "profit", 0.1)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_unknown_model_and_loss():
    with pytest.raises(ValueError):
        build_model(4, 2, ModelConfig(kind="xgb"))
    with pytest.raises(ValueError):
        compute_loss(torch.zeros(2), torch.zeros(2), "nope", 0.0)


def test_softsign_profit_loss_value():
    out = torch.tensor([1.0, -3.0])  # softsign → 0.5, −0.75
    y = torch.tensor([2.0, -1.0])
    # −mean(y·pos − c·|pos|) = −mean(1 − 0.05, 0.75 − 0.075)
    expected = -((1.0 - 0.05) + (0.75 - 0.075)) / 2
    assert softsign_profit_loss(out, y, 0.1).item() == pytest.approx(expected)
    assert output_to_signal(out, "profit").tolist() == pytest.approx([0.5, -0.75])
    assert output_to_signal(out, "mse").tolist() == pytest.approx([1.0, -3.0])


# ------------------------------------------------------------------------------------- backtest

PIP = 0.0001


def bt(df, signal, **kw):
    cfg = BacktestConfig(**{"threshold": 0.1, "max_positions": 1, "spread_pips": 0.0, "sizing": "threshold", **kw})
    return run_backtest(df, np.asarray(signal, dtype=float), cfg, PIP)


def test_entry_on_next_open_and_exit_on_opposite_signal():
    df = make_bars(close=[1.0, 1.001, 1.002, 1.003, 1.002], open_=[1.0, 1.0005, 1.0015, 1.0025, 1.0028])
    res = bt(df, [0.5, 0.5, 0.0, -0.5, 0.0])
    t = res.trades
    assert len(t) == 2
    # long: signál na svíčce 0 → vstup na open[1]; opačný signál na svíčce 3 → výstup na open[4]
    assert (t.loc[0, "entry_idx"], t.loc[0, "exit_idx"], t.loc[0, "direction"]) == (1, 4, 1)
    assert t.loc[0, "entry_price"] == pytest.approx(1.0005)
    assert t.loc[0, "exit_price"] == pytest.approx(1.0028)
    assert t.loc[0, "pips"] == pytest.approx(23.0)
    # short otevřený na open[4], uzavřený na konci na posledním close
    assert (t.loc[1, "direction"], t.loc[1, "exit_idx"]) == (-1, 4)
    assert t.loc[1, "pips"] == pytest.approx((1.0028 - 1.002) / PIP)
    assert res.equity_pips.iloc[-1] == pytest.approx(t["pips"].sum())


def test_spread_threshold_and_nan_signal():
    df = make_bars(close=[1.0] * 6)
    assert len(bt(df, [0.05, -0.05, 0.05, np.nan, 0.0, 0.0]).trades) == 0  # pod prahem / NaN = nic
    res = bt(df, [0.5, -0.5, 0, 0, 0, 0], spread_pips=1.5)
    assert len(res.trades) == 2 and np.allclose(res.trades["pips"], -1.5)


def test_pyramiding_up_to_max_positions():
    df = make_bars(close=np.linspace(1.0, 1.01, 8))
    res = bt(df, [0.5] * 5 + [-0.5, 0, 0], max_positions=3)
    longs = res.trades[res.trades["direction"] == 1]
    assert len(longs) == 3
    assert longs["entry_idx"].tolist() == [1, 2, 3]
    assert (longs["exit_idx"] == 6).all()


def test_exit_on_weak_signal_and_max_hold():
    df = make_bars(close=np.linspace(1.0, 1.01, 10))
    weak = bt(df, [0.5, 0.5, 0.0, 0, 0, 0, 0, 0, 0, 0], exit_on_weak=True)
    assert weak.trades[["entry_idx", "exit_idx"]].values.tolist() == [[1, 3]]
    held = bt(df, [0.5] + [0.0] * 9, max_hold=2)
    assert held.trades[["entry_idx", "exit_idx"]].values.tolist() == [[1, 3]]


def prop(df, signal, **kw):
    return bt(df, signal, **{"sizing": "proportional", **kw})


def test_proportional_position_pnl_by_hand():
    close = [1.0000, 1.0010, 1.0020, 1.0030, 1.0040, 1.0050]
    open_ = [1.0000, 1.0005, 1.0015, 1.0025, 1.0035, 1.0045]
    res = prop(make_bars(close, open_), [0.5, 0.5, 0.0, 0, 0, 0])
    # signál svíčky 0 → vstup na open[1], signál 2 = 0 → výstup na open[3]; pozice 0.5
    assert res.trades[["entry_idx", "exit_idx", "direction"]].values.tolist() == [[1, 3, 1]]
    assert res.trades["pips"].iloc[0] == pytest.approx(0.5 * (1.0025 - 1.0005) / PIP)
    assert res.equity_pips.iloc[-1] == pytest.approx(res.trades["pips"].sum())


def test_proportional_costs_half_spread_per_unit_of_turnover():
    flat = make_bars([1.0] * 6)
    res = prop(flat, [1.0, -1.0, 0.0, 0, 0, 0], spread_pips=2.0)
    # 0→1 (1 pip), 1→−1 (2 pipy), −1→0 (1 pip): každý obchod tam a zpět = jeden spread
    assert res.trades["pips"].tolist() == pytest.approx([-2.0, -2.0])
    assert res.equity_pips.iloc[-1] == pytest.approx(-4.0)
    resized = prop(flat, [1.0, 0.5, 0.5, 0.5, 0.5, 0.5], spread_pips=2.0)
    assert resized.trades["pips"].tolist() == pytest.approx([-(1.0 + 0.5 + 0.5)])  # vstup, zmenšení, výstup


def test_proportional_threshold_and_size_cap():
    rising = make_bars(np.linspace(1.0, 1.005, 6))
    assert prop(rising, [0.05] * 6).trades.empty  # pod prahem = bez pozice
    capped = prop(rising, [5.0] * 6, max_positions=2)
    uncapped_unit = prop(rising, [1.0] * 6)
    assert capped.trades["pips"].iloc[0] == pytest.approx(2 * uncapped_unit.trades["pips"].iloc[0])


def test_metrics_by_segment():
    rng = np.random.default_rng(1)
    df = make_bars(close=1 + np.cumsum(rng.normal(0, 1e-4, 400)))
    sig = np.sign(rng.normal(size=400)) * 0.5
    res = run_backtest(df, sig, BacktestConfig(), PIP, Splits.from_fractions(400, 0.5, 0.25))
    m = res.metrics
    assert list(m.index) == ["train", "val", "test", "all"]
    assert m.loc[["train", "val", "test"], "trades"].sum() == m.loc["all", "trades"]
    assert m.loc["all", "total_pips"] == pytest.approx(res.trades["pips"].sum())
    assert (m["max_drawdown_pips"] >= 0).all()
    assert ((m["max_drawdown_%"] >= 0) & (m["max_drawdown_%"] <= 100)).all()
    assert ((m["exposure_%"] > 0) & (m["exposure_%"] <= 100)).all()
    assert m.loc["all", "payoff"] == pytest.approx(m.loc["all", "avg_win_pips"] / -m.loc["all", "avg_loss_pips"])
    assert set(res.trades["segment"]) <= {"train", "val", "test"}


def test_drawdown_percent_and_streaks_by_hand():
    idx = pd.date_range("2024-01-01", periods=4, freq="15min", name="time")
    equity = pd.Series([0.0, 100.0, 50.0, 150.0], index=idx)  # pips
    close = pd.Series([1.0, 1.01, 1.005, 1.015], index=idx)
    trades = pd.DataFrame(
        {"pips": [100.0, -20.0, -30.0, 100.0], "direction": [1, -1, 1, 1], "entry_idx": [0, 1, 2, 2],
         "exit_idx": [1, 2, 3, 3]}
    )  # fmt: skip
    m = _segment_metrics(trades, equity, close, PIP)
    assert m["max_drawdown_pips"] == 50
    assert m["max_drawdown_%"] == pytest.approx(0.5 / 101 * 100)  # účet 100 % → 101 % → 100,5 %
    assert m["return_%"] == pytest.approx(1.5)
    assert m["max_dd_days"] == pytest.approx(15 / 1440)  # pod maximem jen jednu svíčku
    assert m["max_loss_streak"] == 2
    assert m["payoff"] == pytest.approx(100 / 25)
    assert m["recovery_factor"] == pytest.approx(150 / 50)
    assert m["exposure_%"] == pytest.approx(75)


def test_backtest_length_mismatch():
    with pytest.raises(ValueError):
        bt(make_bars(close=[1.0, 1.0]), [0.5])


# ------------------------------------------------------------------------------------- grafy


def _payload(html: str) -> dict:
    return json.loads(re.search(r"const D = (\{.*?\});\n", html, re.S).group(1))


def test_chart_payload_uses_unix_seconds_and_marks_events(small_bars):
    df = small_bars.iloc[:300]
    trades = pd.DataFrame(
        {
            "entry_time": [df.index[10]], "exit_time": [df.index[20]], "entry_price": [1.1], "exit_price": [1.2],
            "direction": [1], "pips": [100.0],
        }
    )  # fmt: skip
    html = price_chart_html(
        df,
        overlays=[Series("JMA 5", np.r_[[np.nan] * 5, df["close"].to_numpy()[5:]])],
        panes=[Pane("eq", [Series("eq", np.zeros(len(df)), kind="histogram")])],
        trades=trades,
        events=[(df.index[100], "VAL", "#f00")],
        segments=[(0, 100, "TRAIN", "#00f"), (100, 100, "prázdná", "#0f0"), (100, 300, "VAL", "#f00")],
    )
    d = _payload(html)
    assert d["time"][0] == int(df.index[0].timestamp())  # sekundy, ne µs/ns (pandas 3)
    assert d["time"][1] - d["time"][0] == 15 * 60
    assert d["events"][0][0] == d["time"][100]
    assert d["segments"] == [[0, 100, "TRAIN", "#00f"], [100, 300, "VAL", "#f00"]]  # prázdná část vypadne
    assert html.index("class SegmentsPrimitive") < html.index("new SegmentsPrimitive")  # třída až po použití = chyba JS
    assert d["trades"][0][0] == d["time"][10] and d["trades"][0][2] == d["time"][20]
    assert d["overlays"][0]["values"][:5] == [None] * 5
    assert "lightweight-charts@5" in html


def test_learning_curve_figure():
    hist = [
        {"epoch": 1, "train_loss": 1.0, "val_loss": 1.1, "val_hit_rate": 0.5, "val_edge": 0.0, "best": True},
        {"epoch": 2, "train_loss": 0.9, "val_loss": 1.2, "val_hit_rate": 0.52, "val_edge": 0.01, "best": False},
    ]
    fig = learning_curve_figure(hist)
    names = {t.name for t in fig.data}
    assert {"train loss", "val loss", "hit rate %"} <= names


def test_metrics_table_has_every_metric_with_explanation():
    from mlfx.ui import METRIC_LABELS, metrics_table

    rng = np.random.default_rng(3)
    df = make_bars(close=1 + np.cumsum(rng.normal(0, 1e-4, 300)))
    sig = np.sign(rng.normal(size=300)) * 0.5
    res = run_backtest(df, sig, BacktestConfig(), PIP, Splits.from_fractions(300, 0.6, 0.2))
    assert list(res.metrics.columns) == list(METRIC_LABELS)  # pořadí popisků odpovídá metrikám
    table = metrics_table(res.metrics)
    parts = ["train (učení)", "val (early stopping)", "test (out of sample)", "celkem"]
    assert list(table.columns) == [*parts, "co to je"]
    assert table.loc["max. drawdown %", "co to je"].startswith("Největší pokles účtu")
