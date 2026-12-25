import numpy as np
import pandas as pd
import pytest

from mlfx.dataset import Splits, Standardizer, make_target, prepare_arrays, sample_indices, window_valid_mask
from mlfx.features import FeatureSpec, compute_features, parse_features
from mlfx.jma import WARMUP, jma
from tests.reference.ta2_reference import jma as reference_jma

# ------------------------------------------------------------------------------------- JMA


@pytest.mark.parametrize(("period", "phase"), [(5, 0), (14, 100), (50, -100), (500, 0), (1, 0), (7.5, 30)])
def test_jma_matches_original_python_implementation(period, phase):
    rng = np.random.default_rng(int(period * 10) + 1)
    x = 1.1 + np.cumsum(rng.normal(0, 1e-3, 1500))
    ours = jma(x, period, phase)
    ref = reference_jma(list(x), period, phase)
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-12, equal_nan=True)


def test_jma_warmup_and_constant_series():
    out = jma(np.full(200, 1.25), 10, 0)
    assert np.isnan(out[:WARMUP]).all()
    np.testing.assert_allclose(out[WARMUP:], 1.25)


def test_jma_rejects_nan():
    with pytest.raises(ValueError):
        jma(np.array([1.0, np.nan, 2.0] * 20), 5)


def test_jma_is_causal():
    rng = np.random.default_rng(0)
    x = 1 + np.cumsum(rng.normal(0, 1e-3, 400))
    y = x.copy()
    y[300:] += 0.5  # změna budoucnosti nesmí ovlivnit minulost
    np.testing.assert_array_equal(jma(x, 20)[:300], jma(y, 20)[:300])


# ------------------------------------------------------------------------------------- featury


def test_parse_features_and_names():
    specs = parse_features("ret, jma:50, jma_slope:5:100:3, jmacd:50:5, rsi:14, hour")
    assert [s.name for s in specs] == ["ret", "jma:50", "jma_slope:5:100:3", "jmacd:50:5", "rsi:14", "hour"]
    assert specs[-1].columns == ["hour:sin", "hour:cos"]


@pytest.mark.parametrize("bad", ["foo", "jma", "jma:a", "jma:5:0:0", "jmacd:5", "rsi:0", ""])
def test_parse_features_rejects_invalid(bad):
    with pytest.raises(ValueError):
        parse_features([bad] if bad else [])


def test_compute_features_shapes_and_definitions(small_bars):
    specs = parse_features(["ret", "range", "jma:20", "jma_slope:20", "jmacd:20:5", "rsi:14", "hour"])
    f = compute_features(small_bars, specs)
    assert len(f) == len(small_bars)
    assert list(f.columns) == ["ret", "range", "jma:20", "jma_slope:20", "jmacd:20:5", "rsi:14", "hour:sin", "hour:cos"]
    close = small_bars["close"].to_numpy()
    line = jma(close, 20)
    t = 500
    assert f["jma:20"].iloc[t] == pytest.approx(np.log(line[t] / close[t]))
    assert f["jma_slope:20"].iloc[t] == pytest.approx(np.log(line[t] / line[t - 1]))
    assert f["ret"].iloc[t] == pytest.approx(np.log(close[t] / close[t - 1]))
    assert f["rsi:14"].dropna().between(-1, 1).all()
    # warmup je NaN, potom už žádné NaN
    assert f["jma:20"].iloc[: FeatureSpec.parse("jma:20").warmup].isna().all()
    assert not f.iloc[200:].isna().any().any()


def test_features_do_not_look_ahead(small_bars):
    specs = parse_features(["ret", "range", "jma:50", "jma_slope:5", "jmacd:50:5", "rsi:14"])
    cut = 1500
    full = compute_features(small_bars, specs)
    changed = small_bars.copy()
    changed.iloc[cut:, :4] *= 1.05
    other = compute_features(changed, specs)
    pd.testing.assert_frame_equal(full.iloc[:cut], other.iloc[:cut])


# ------------------------------------------------------------------------------------- dataset


def test_make_target_return_and_swing():
    close = np.array([1.0, 2.0, 4.0, 3.0, 1.0])
    ret = make_target(close, 2, "return")
    np.testing.assert_allclose(ret[:3], np.log([4.0, 1.5, 0.25]))
    assert np.isnan(ret[3:]).all()
    swing = make_target(close, 2, "swing")
    # okno [1,2,4]: (4 + 1 − 2) / 1 = 3
    assert swing[0] == pytest.approx(3.0)
    assert swing[2] == pytest.approx((4 + 1 - 8) / 4)
    with pytest.raises(ValueError):
        make_target(close, 1, "nope")


def test_splits_and_purged_sample_indices():
    n, horizon = 1000, 10
    splits = Splits.from_fractions(n, 0.6, 0.2)
    assert (splits.train_end, splits.val_end) == (600, 800)
    valid = np.ones(n, dtype=bool)
    target = np.zeros(n)
    tr = sample_indices(valid, target, splits, "train", horizon)
    va = sample_indices(valid, target, splits, "val", horizon)
    te = sample_indices(valid, target, splits, "test", horizon)
    # cíl vzorku (t + horizon) leží ve stejné části → žádný únik přes překrývající se cíle
    assert tr.max() + horizon < splits.train_end
    assert va.min() >= splits.train_end and va.max() + horizon < splits.val_end
    assert te.min() >= splits.val_end and te.max() + horizon < n
    assert list(splits.segment_of(np.array([0, 599, 600, 799, 800]))) == ["train", "train", "val", "val", "test"]
    with pytest.raises(ValueError):
        Splits.from_fractions(n, 0.9, 0.3)


def test_window_valid_mask():
    x = np.ones((10, 2))
    x[4, 1] = np.nan
    mask = window_valid_mask(x, 3)
    assert mask.tolist() == [False, False, True, True, False, False, False, True, True, True]


def test_standardizer_fitted_on_train_only():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 600), rng.normal(100, 1, 400)])
    feats = pd.DataFrame({"a": x})
    splits = Splits.from_fractions(1000, 0.6, 0.2)
    arr = prepare_arrays(feats, np.zeros(1000), splits, window=1, horizon=1)
    assert abs(arr["scaler"].mean[0]) < 0.3  # ne ~40 jako by vyšlo z celé řady
    s = Standardizer.from_dict(arr["scaler"].to_dict())
    np.testing.assert_allclose(s.transform(x[:, None]), arr["scaler"].transform(x[:, None]))
