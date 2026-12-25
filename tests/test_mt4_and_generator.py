import numpy as np
import pandas as pd
import pytest

from mlfx.generator import GeneratorConfig, _regime_drift, generate_ohlcv, trading_calendar
from mlfx.mt4 import infer_digits, parse_symbol_filename, pip_size, read_mt4_csv, write_mt4_csv
from tests.conftest import REAL_DATA

# ------------------------------------------------------------------------------------- MT4 CSV


def test_read_real_mt4_file_keeps_first_row_and_date():
    df = read_mt4_csv(REAL_DATA / "EURUSD15.csv")
    # Starý kód četl CSV s hlavičkou a první svíčku ztratil.
    assert df.index[0] == pd.Timestamp("2018-08-30 14:15")
    assert df.iloc[0].tolist() == [1.16905, 1.16924, 1.16856, 1.16903, 1254]
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.is_monotonic_increasing


def test_write_read_roundtrip_matches_mt4_format(tmp_path, small_bars):
    path = write_mt4_csv(small_bars, tmp_path / "SYNTH15.csv", digits=5)
    first = path.read_text(encoding="utf-8").splitlines()[0]
    date, clock, *nums = first.split(",")
    assert len(date) == 10 and date[4] == "." and len(clock) == 5 and clock[2] == ":"
    assert len(nums) == 5 and all(len(n.split(".")[1]) == 5 for n in nums[:4]) and nums[4].isdigit()
    back = read_mt4_csv(path)
    pd.testing.assert_frame_equal(back, small_bars, check_freq=False, check_index_type=False)


def test_real_and_generated_files_have_same_layout(tmp_path, small_bars):
    real = (REAL_DATA / "EURUSD15.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    path = write_mt4_csv(small_bars, tmp_path / "X15.csv")
    synth = path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert [len(x) for x in real[:2]] == [len(x) for x in synth[:2]]
    assert len(real) == len(synth) == 7


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("EURUSD15.csv", ("EURUSD", 15)),
        ("USDJPY240.csv", ("USDJPY", 240)),
        ("US5001440.csv", ("US500", 1440)),
        ("ABC7.csv", ("ABC", 7)),
        ("SYNTH", ("SYNTH", None)),
    ],
)
def test_parse_symbol_filename(name, expected):
    assert parse_symbol_filename(name) == expected


def test_infer_digits_and_pip_size():
    assert infer_digits(read_mt4_csv(REAL_DATA / "EURUSD15.csv")["close"]) == 5
    assert infer_digits(read_mt4_csv(REAL_DATA / "USDJPY60.csv")["close"]) == 3
    assert pip_size(5) == pytest.approx(0.0001)
    assert pip_size(3) == pytest.approx(0.01)
    assert pip_size(2) == pytest.approx(0.01)


# ------------------------------------------------------------------------------------- generátor


def test_calendar_is_forex_week_without_weekends_and_holidays():
    cal = trading_calendar("2020-01-06", 5.0, 15)
    assert cal[0] == pd.Timestamp("2020-01-06 00:00")
    assert set(cal.day_of_week) == {0, 1, 2, 3, 4}
    assert not ((cal.month == 12) & (cal.day == 25)).any()
    assert not ((cal.month == 1) & (cal.day == 1)).any()
    # 5 let × ~260 obchodních dnů × 96 svíček
    assert 123_000 < len(cal) < 126_000


def test_default_generation_is_five_years_of_m15():
    df = generate_ohlcv(GeneratorConfig())
    assert (df.index[-1] - df.index[0]).days >= 5 * 365 - 7
    assert len(df) > 120_000


def test_ohlc_consistency_and_rounding(small_bars):
    df = small_bars
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df["volume"] >= 1).all()
    assert infer_digits(df["close"]) <= 5
    np.testing.assert_allclose(df["close"], df["close"].round(5))


def test_seed_reproducibility():
    a = generate_ohlcv(GeneratorConfig(years=0.05, seed=3))
    b = generate_ohlcv(GeneratorConfig(years=0.05, seed=3))
    c = generate_ohlcv(GeneratorConfig(years=0.05, seed=4))
    pd.testing.assert_frame_equal(a, b)
    assert not a["close"].equals(c["close"])


def test_open_continues_previous_close_except_weekend_gaps():
    df = generate_ohlcv(GeneratorConfig(years=0.2, seed=1, weekend_gap_sigma=20.0))
    jump = (df["open"] - df["close"].shift(1)).abs().iloc[1:]
    weekend = df.index.to_series().diff().iloc[1:] > pd.Timedelta("15min")
    assert jump[~weekend].max() <= 2e-5  # jen zaokrouhlení
    assert jump[weekend].mean() > 10 * jump[~weekend].mean()


@pytest.mark.parametrize("vol", [0.05, 0.15])
def test_annual_volatility_close_to_target(vol):
    df = generate_ohlcv(GeneratorConfig(years=2, annual_volatility=vol, trend_strength=0.0, seed=11))
    lr = np.log(df["close"]).diff().dropna()
    realized = lr.std() * np.sqrt(260 * 96)
    assert realized == pytest.approx(vol, rel=0.2)


def test_intraday_seasonality_in_volume_and_volatility():
    df = generate_ohlcv(GeneratorConfig(years=1, seed=5))
    by_hour = df.groupby(df.index.hour)
    vol = np.log(df["close"]).diff().groupby(df.index.hour).std()
    assert by_hour["volume"].mean()[17] > 2 * by_hour["volume"].mean()[0]
    assert vol[17] > 2 * vol[6]


def test_regime_lengths_stay_within_min_and_max():
    drift = _regime_drift(20_000, 30, 80, np.random.default_rng(1))
    change = np.flatnonzero(np.diff(drift) != 0) + 1
    lengths = np.diff(np.concatenate([[0], change]))  # poslední (useknutý) úsek se nepočítá
    assert lengths.min() >= 30 and lengths.max() <= 80
    assert lengths.min() < 40 and lengths.max() > 70  # rozsah je opravdu využitý


def test_fixed_regime_length_when_min_equals_max():
    drift = _regime_drift(1_000, 25, 25, np.random.default_rng(2))
    change = np.flatnonzero(np.diff(drift) != 0) + 1
    assert set(np.diff(np.concatenate([[0], change]))) == {25}


@pytest.mark.parametrize("lo, hi", [(0, 10), (50, 10)])
def test_invalid_trend_lengths_raise(lo, hi):
    with pytest.raises(ValueError, match="Délka trendu"):
        generate_ohlcv(GeneratorConfig(years=0.05, trend_min_bars=lo, trend_max_bars=hi))


def test_zero_volatility_is_rejected():
    with pytest.raises(ValueError, match="volatilita"):
        generate_ohlcv(GeneratorConfig(years=0.05, annual_volatility=0.0))


def test_extreme_volatility_clustering_and_strong_trend_do_not_break():
    cfg = GeneratorConfig(
        years=0.5, annual_volatility=0.1, vol_persistence=0.999, vol_of_vol=0.4, trend_strength=2.0,
        trend_min_bars=50, trend_max_bars=50, intraday_seasonality=False,
    )  # fmt: skip
    df = generate_ohlcv(cfg)
    assert np.isfinite(df.to_numpy(dtype=float)).all()
    assert df["volume"].max() <= 50 * cfg.base_tick_volume * 1.5
    assert (df["high"] > df["low"]).mean() > 0.5  # šum nezmizel – svíčky nejsou ploché
