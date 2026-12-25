"""Volitelné featury modelu zadávané textovou specifikací, např. ``"jma:50"`` nebo ``"jmacd:50:5"``.

Každá featura je stacionární (poměr vůči ceně, log-výnos, oscilátor), takže se nemusí
škálovat podle min/max celé řady jako ve starém kódu, kde škálování vidělo i budoucnost.
Standardizace (průměr/odchylka) se fituje jen na trénovací části v ``dataset.py``.

Dostupné featury (parametry v hranatých závorkách jsou volitelné):

=========================  ==========================================================
``ret``                    log-výnos close/close[-1]
``range``                  log(high/low) – volatilita svíčky
``jma:P[:PH]``             log(JMA/close) – vzdálenost ceny od JMA s periodou P, fází PH
``jma_slope:P[:PH[:M]]``   log(JMA_t / JMA_{t-M}) – sklon JMA (M=1)
``jmacd:SLOW:FAST[:PH]``   log(JMA_fast / JMA_slow) – „MACD“ ze dvou JMA
``rsi:P``                  (RSI(P) − 50) / 50, Wilderovo vyhlazení
``hour``                   denní sezónnost jako dvojice sin/cos hodiny
=========================  ==========================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .jma import jma

DEFAULT_FEATURES = ["ret", "range", "jma:5", "jma:50", "jma:500", "jma_slope:5", "jma_slope:50", "jma_slope:500"]
AVAILABLE_KINDS = ("ret", "range", "jma", "jma_slope", "jmacd", "rsi", "hour")


@dataclass(frozen=True)
class FeatureSpec:
    kind: str
    params: tuple[float, ...] = ()

    @classmethod
    def parse(cls, text: str) -> FeatureSpec:
        parts = [p.strip() for p in text.strip().split(":")]
        kind, raw = parts[0].lower(), parts[1:]
        if kind not in AVAILABLE_KINDS:
            raise ValueError(f"Neznámá featura '{text}'. Dostupné: {', '.join(AVAILABLE_KINDS)}")
        try:
            params = tuple(float(p) for p in raw)
        except ValueError as exc:
            raise ValueError(f"Parametry featury '{text}' musí být čísla.") from exc
        required = {"ret": 0, "range": 0, "hour": 0, "jma": 1, "jma_slope": 1, "jmacd": 2, "rsi": 1}[kind]
        maximum = {"ret": 0, "range": 0, "hour": 0, "jma": 2, "jma_slope": 3, "jmacd": 3, "rsi": 1}[kind]
        if not required <= len(params) <= maximum:
            raise ValueError(f"Featura '{kind}' má {required}–{maximum} parametrů, zadáno {len(params)}.")
        if any(p <= 0 for p in params[:1]) and kind not in ("ret", "range", "hour"):
            raise ValueError(f"Perioda featury '{text}' musí být kladná.")
        return cls(kind, params)

    @property
    def name(self) -> str:
        return ":".join([self.kind, *(_fmt(p) for p in self.params)])

    @property
    def columns(self) -> list[str]:
        return [f"{self.name}:sin", f"{self.name}:cos"] if self.kind == "hour" else [self.name]

    @property
    def warmup(self) -> int:
        """Počet úvodních svíček, kdy featura ještě není spolehlivá."""
        if self.kind in ("jma", "jma_slope", "jmacd"):
            return int(max(self.params[:2])) + 30 if self.kind == "jmacd" else int(self.params[0]) + 30
        if self.kind == "rsi":
            return int(self.params[0]) * 3
        return 1


def _fmt(p: float) -> str:
    return str(int(p)) if float(p).is_integer() else str(p)


def parse_features(specs: list[str] | str) -> list[FeatureSpec]:
    if isinstance(specs, str):
        specs = [s for s in specs.replace("\n", ",").split(",") if s.strip()]
    parsed = [FeatureSpec.parse(s) for s in specs]
    if not parsed:
        raise ValueError("Zadej aspoň jednu featuru.")
    return parsed


def jma_of(close: np.ndarray, period: float, phase: float = 0.0) -> np.ndarray:
    return jma(close, period, phase)


def rsi(close: np.ndarray, period: int) -> np.ndarray:
    delta = np.diff(close, prepend=np.nan)
    up = pd.Series(np.clip(delta, 0, None))
    down = pd.Series(np.clip(-delta, 0, None))
    alpha = 1.0 / period
    avg_up = up.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_down = down.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    rs = avg_up / avg_down.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[avg_down == 0] = 100.0
    return out.to_numpy()


def compute_feature(df: pd.DataFrame, spec: FeatureSpec) -> dict[str, np.ndarray]:
    close = df["close"].to_numpy(dtype=np.float64)
    p = spec.params
    if spec.kind == "ret":
        values = np.log(close / np.roll(close, 1))
        values[0] = np.nan
    elif spec.kind == "range":
        values = np.log(df["high"].to_numpy(dtype=float) / df["low"].to_numpy(dtype=float))
    elif spec.kind == "jma":
        line = jma_of(close, p[0], p[1] if len(p) > 1 else 0.0)
        values = np.log(line / close)
    elif spec.kind == "jma_slope":
        line = jma_of(close, p[0], p[1] if len(p) > 1 else 0.0)
        m = int(p[2]) if len(p) > 2 else 1
        values = np.full_like(close, np.nan)
        values[m:] = np.log(line[m:] / line[:-m])
    elif spec.kind == "jmacd":
        phase = p[2] if len(p) > 2 else 0.0
        values = np.log(jma_of(close, p[1], phase) / jma_of(close, p[0], phase))
    elif spec.kind == "rsi":
        values = (rsi(close, int(p[0])) - 50.0) / 50.0
    elif spec.kind == "hour":
        idx = pd.DatetimeIndex(df.index)
        angle = 2 * np.pi * (idx.hour.to_numpy() * 60 + idx.minute.to_numpy()) / 1440.0
        return {spec.columns[0]: np.sin(angle), spec.columns[1]: np.cos(angle)}
    else:  # pragma: no cover - parse() to nepustí
        raise ValueError(spec.kind)
    values = values.astype(np.float64)
    values[: min(spec.warmup, len(values))] = np.nan
    return {spec.name: values}


def compute_features(df: pd.DataFrame, specs: list[FeatureSpec]) -> pd.DataFrame:
    """Spočítá všechny featury do DataFrame se stejným indexem jako ``df``."""
    cols: dict[str, np.ndarray] = {}
    for spec in specs:
        cols.update(compute_feature(df, spec))
    return pd.DataFrame(cols, index=df.index)
