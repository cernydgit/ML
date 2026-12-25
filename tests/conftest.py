from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mlfx.generator import GeneratorConfig, generate_ohlcv

ROOT = Path(__file__).resolve().parents[1]
REAL_DATA = ROOT / "data" / "symbols"


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Každý test má vlastní kořen projektu (data/, models/, reports/) – nic nepíše do repozitáře."""
    monkeypatch.setenv("MLFX_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture(scope="session")
def small_bars() -> pd.DataFrame:
    """~3 měsíce M15 syntetických dat."""
    return generate_ohlcv(GeneratorConfig(years=0.25, seed=7))


def make_bars(close, open_=None) -> pd.DataFrame:
    """Ručně zadané svíčky pro deterministické testy backtestu."""
    close = np.asarray(close, dtype=float)
    open_ = np.asarray(open_ if open_ is not None else close, dtype=float)
    idx = pd.date_range("2024-01-01", periods=len(close), freq="15min", name="time")
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume": np.ones(len(close), dtype=np.int64),
        },
        index=idx,
    )
