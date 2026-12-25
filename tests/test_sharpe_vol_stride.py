"""Sharpe ztráta s náklady za obrat, škálování volatilitou a řidší vzorkování."""

import numpy as np
import pandas as pd
import pytest
import torch

from mlfx.dataset import Splits, ewma_volatility, sample_indices, vol_factor
from mlfx.models import compute_loss, output_to_signal, sharpe_loss
from mlfx.training import TrainConfig, _batches


def test_sharpe_loss_prefers_steady_profit_and_penalises_turnover():
    y = torch.tensor([1.0, 1.0, -1.0, -1.0, 1.0, 1.0])
    right = torch.atanh(torch.tensor([0.9, 0.9, -0.9, -0.9, 0.9, 0.9]))
    wrong = -right
    assert sharpe_loss(right, y, 0.0) < 0 < sharpe_loss(wrong, y, 0.0)
    # stejný směr, ale s náklady za obrat je Sharpe horší (ztráta vyšší)
    assert sharpe_loss(right, y, 0.5) > sharpe_loss(right, y, 0.0)
    # bez otáčení (stále long) se obrat neplatí, jen vstup se nepočítá (první prvek)
    hold = torch.full((6,), 2.0)
    assert sharpe_loss(hold, y, 0.5) == pytest.approx(sharpe_loss(hold, y, 0.0).item())
    assert compute_loss(right, y, "sharpe", 0.0).item() == pytest.approx(sharpe_loss(right, y, 0.0).item())
    assert output_to_signal(torch.tensor([10.0]), "sharpe").item() == pytest.approx(1.0)


def test_sharpe_turnover_uses_scaled_position():
    y = torch.tensor([1.0, -2.0, 3.0, 0.5])
    out = torch.atanh(torch.full((4,), 0.5))  # signál se nemění
    same, resized = torch.ones(4), torch.tensor([1.0, 2.0, 1.0, 2.0])
    # stejná velikost pozice → žádný obrat, náklady nehrají roli
    assert sharpe_loss(out, y, 1.0, same).item() == pytest.approx(sharpe_loss(out, y, 0.0, same).item())
    # velikost se mění škálováním volatilitou → obrat se platí
    assert sharpe_loss(out, y, 1.0, resized).item() != pytest.approx(sharpe_loss(out, y, 0.0, resized).item())


def test_ewma_volatility_is_causal_and_vol_factor_capped():
    rng = np.random.default_rng(0)
    close = 1.1 * np.exp(np.cumsum(rng.normal(0, 1e-3, 500)))
    sigma = ewma_volatility(close, 50)
    changed = close.copy()
    changed[300:] *= 1.05
    np.testing.assert_allclose(ewma_volatility(changed, 50)[:300], sigma[:300])  # budoucnost nemění minulost
    assert np.isnan(sigma[:10]).all() and np.isfinite(sigma[100:]).all()
    assert sigma[200] == pytest.approx(1e-3, rel=0.3)
    f = vol_factor(np.array([1e-3, 1e-4, 1e-2, np.nan]), 1e-3)
    assert f[0] == pytest.approx(1.0) and f[1] == 3.0 and f[2] == pytest.approx(0.1) and np.isnan(f[3])


def test_stride_makes_targets_non_overlapping():
    valid = np.ones(100, dtype=bool)
    target = np.ones(100)
    splits = Splits(100, 60, 80)
    t = sample_indices(valid, target, splits, "train", horizon=4, stride=4)
    assert t.tolist() == list(range(0, 56, 4))
    assert TrainConfig(horizon=4).stride == 4 and TrainConfig(horizon=4, sample_stride=1).stride == 1


def test_contiguous_batches_keep_time_order():
    idx = np.arange(10, 170)
    batches = list(_batches(idx, 8, True, np.random.default_rng(1), contiguous=True))
    assert sorted(np.concatenate(batches).tolist()) == idx.tolist()
    assert all(np.all(np.diff(b) == 1) for b in batches)  # uvnitř dávky souvisle
    assert [b[0] for b in batches] != sorted(b[0] for b in batches)  # pořadí dávek zamíchané


def test_old_models_keep_old_behaviour():
    old = TrainConfig().to_dict()
    for key in ("vol_scale", "sample_stride", "spread_pips", "vol_span"):
        old.pop(key)
    old.update(loss="profit", horizon=8)
    cfg = TrainConfig.from_dict(old)
    assert cfg.vol_scale is False and cfg.stride == 1 and not cfg.uses_vol_scale


def test_position_loss_needs_return_target():
    with pytest.raises(ValueError, match="cíl 'return'"):
        TrainConfig(loss="sharpe", target="swing").validate()
    TrainConfig(loss="mse", target="swing").validate()


def test_sharpe_training_end_to_end(small_bars):
    from mlfx.training import predict_signal, train

    cfg = TrainConfig(features=["ret", "range"], window=8, epochs=2, batch_size=256, device="cpu", max_bars=4000)
    res = train(cfg, small_bars)
    assert res.meta["vol_ref"] > 0 and res.meta["samples"]["train"] > 100
    sig = predict_signal(res.model, res.meta, small_bars.iloc[-4000:])
    assert np.nanmax(np.abs(sig)) <= 3 and np.isfinite(sig[-100:]).all()
    assert isinstance(pd.Series(sig).dropna().iloc[0], float)
