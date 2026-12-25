"""Čtení a zápis CSV ve formátu, který exportuje MetaTrader 4 (History Center → Export).

Formát řádku (bez hlavičky)::

    2018.08.30,14:15,1.16905,1.16924,1.16856,1.16903,1254
    datum,     čas,  open,   high,   low,    close,  tick volume
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]
_FILE_RE = re.compile(r"^(?P<symbol>.*\D)(?P<tf>\d+)$")
MT4_TIMEFRAMES = (1, 5, 15, 30, 60, 240, 1440, 10080, 43200)


def read_mt4_csv(path: str | Path) -> pd.DataFrame:
    """Načte MT4 CSV do DataFrame s ``DatetimeIndex`` ``time`` a sloupci open/high/low/close/volume.

    Starý kód četl soubor přes ``pd.read_csv(path)`` bez ``header=None``, takže první svíčka
    se ztratila jako hlavička a datum se ignorovalo. Tady se čte vše.
    """
    raw = pd.read_csv(
        path,
        header=None,
        names=["date", "clock", *COLUMNS],
        dtype={"date": str, "clock": str},
    )
    time = pd.to_datetime(raw["date"] + " " + raw["clock"], format="%Y.%m.%d %H:%M")
    df = raw[COLUMNS].astype({"open": float, "high": float, "low": float, "close": float, "volume": "int64"})
    df.index = pd.DatetimeIndex(time, name="time")
    return df


def write_mt4_csv(df: pd.DataFrame, path: str | Path, digits: int = 5) -> Path:
    """Uloží OHLCV DataFrame (index = čas) do MT4 formátu se zadaným počtem desetinných míst."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    idx = pd.DatetimeIndex(df.index)
    out = pd.DataFrame(
        {
            "date": idx.strftime("%Y.%m.%d"),
            "clock": idx.strftime("%H:%M"),
            **{c: df[c].to_numpy() for c in ["open", "high", "low", "close"]},
            "volume": df["volume"].to_numpy().astype(np.int64),
        }
    )
    out.to_csv(path, header=False, index=False, float_format=f"%.{digits}f", lineterminator="\n")
    return path


def parse_symbol_filename(path: str | Path) -> tuple[str, int | None]:
    """``EURUSD15.csv`` → (``"EURUSD"``, 15), ``US5001440.csv`` → (``"US500"``, 1440).

    Bere nejdelší standardní MT4 periodu, kterou název končí; jinak libovolné koncové číslo.
    """
    stem = Path(path).stem
    for tf in sorted(MT4_TIMEFRAMES, key=lambda t: -len(str(t))):
        if stem.endswith(str(tf)) and len(stem) > len(str(tf)):
            return stem[: -len(str(tf))], tf
    m = _FILE_RE.match(stem)
    if not m:
        return stem, None
    return m["symbol"], int(m["tf"])


def infer_digits(close: np.ndarray | pd.Series) -> int:
    """Odhadne počet desetinných míst ceny (5 pro EURUSD, 3 pro USDJPY, …)."""
    values = np.asarray(close, dtype=float)[:500]
    for d in range(0, 7):
        if np.allclose(values, np.round(values, d), atol=10 ** -(d + 2)):
            return d
    return 6


def pip_size(digits: int) -> float:
    """Velikost pipu: u 5/3místných kotací je to 10 bodů (0.0001 resp. 0.01), jinak 1 bod."""
    if digits in (3, 5):
        return 10.0 ** -(digits - 1)
    return 10.0**-digits
