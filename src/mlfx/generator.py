"""Generátor syntetických forexových svíček ve stejném tvaru, jaký exportuje MetaTrader 4.

Model ceny (log-cena, simulovaná po minutových krocích a agregovaná do svíček):

* **obchodní kalendář** jako u MT4 brokera s časem GMT+2/3: pondělí 00:00 – pátek 23:45,
  víkendy a volitelně 25. 12. a 1. 1. chybí,
* **trendové režimy** (zigzag): úseky s konstantním driftem, jejichž délka je rovnoměrně
  náhodná mezi ``trend_min_bars`` a ``trend_max_bars`` svíčkami – to je
  „signál“, který se může model naučit,
* **shlukování volatility**: AR(1) proces v log-volatilitě (podobně jako GARCH),
* **denní sezónnost** volatility a tick volume podle hodin (profil změřený na reálném
  EURUSD M15 z ``data/symbols``),
* **víkendové gapy** na pondělním otevření.

Výchozí parametry dávají roční volatilitu kolem 7–8 %, podobně jako EURUSD.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np
import pandas as pd
from numba import njit

# Směrodatná odchylka 15min výnosů EURUSD podle hodiny (čas brokera), normalizováno níže.
_HOURLY_VOL = np.array(
    [0.337, 0.254, 0.289, 0.351, 0.323, 0.252, 0.219, 0.232, 0.309, 0.467, 0.595, 0.510,
     0.465, 0.442, 0.527, 0.631, 0.662, 0.898, 0.529, 0.439, 0.411, 0.437, 0.619, 0.238]
)  # fmt: skip
# Průměrný tick volume podle hodiny.
_HOURLY_VOLUME = np.array(
    [248, 280, 339, 465, 443, 366, 298, 299, 382, 783, 1049, 903,
     800, 749, 834, 1119, 1194, 1322, 1020, 712, 603, 613, 490, 256], dtype=float
)  # fmt: skip

TRADING_DAYS_PER_YEAR = 260
MAX_LOG_VOL = 3.0
MAX_VOLUME_RATIO = 50.0


@dataclass
class GeneratorConfig:
    """Parametry generátoru. Všechny mají rozumné výchozí hodnoty."""

    start: str = "2020-01-06"
    years: float = 5.0
    timeframe_minutes: int = 15
    start_price: float = 1.10
    digits: int = 5
    annual_volatility: float = 0.075
    """Roční volatilita = směrodatná odchylka ročních log-výnosů (0.075 = 7,5 %, typicky EURUSD)."""
    vol_persistence: float = 0.995
    """Autokorelace log-volatility mezi svíčkami (0 = žádné shlukování)."""
    vol_of_vol: float = 0.06
    """Směrodatná odchylka šoku log-volatility za svíčku."""
    trend_min_bars: int = 50
    """Minimální délka trendového režimu ve svíčkách."""
    trend_max_bars: int = 350
    """Maximální délka trendového režimu ve svíčkách (délka je rovnoměrně náhodná v [min, max])."""
    trend_strength: float = 0.05
    """Drift režimu jako násobek směrodatné odchylky svíčky (0 = čistá náhodná procházka)."""
    intraday_seasonality: bool = True
    weekend_gap_sigma: float = 4.0
    """Směrodatná odchylka víkendového gapu v násobcích odchylky svíčky."""
    skip_holidays: bool = True
    base_tick_volume: float = 600.0
    substeps: int = 15
    seed: int | None = 42

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> GeneratorConfig:
        """Vytvoří konfiguraci ze slovníku; klíče, které konfigurace nezná, ignoruje."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def trading_calendar(
    start: str | pd.Timestamp, years: float, timeframe_minutes: int = 15, skip_holidays: bool = True
) -> pd.DatetimeIndex:
    """Časy otevření svíček Po 00:00 – Pá 23:59 v čase brokera."""
    start = pd.Timestamp(start).normalize()
    end = start + pd.DateOffset(days=round(365.25 * years))
    idx = pd.date_range(start, end, freq=f"{timeframe_minutes}min", inclusive="left")
    mask = idx.day_of_week < 5
    if skip_holidays:
        mask &= ~(((idx.month == 12) & (idx.day == 25)) | ((idx.month == 1) & (idx.day == 1)))
    return pd.DatetimeIndex(idx[mask], name="time")


@njit(cache=True)
def _ar1(shocks: np.ndarray, phi: float) -> np.ndarray:
    out = np.empty_like(shocks)
    acc = 0.0
    for i in range(shocks.shape[0]):
        acc = phi * acc + shocks[i]
        out[i] = acc
    return out


def _regime_drift(n: int, min_len: int, max_len: int, rng: np.random.Generator) -> np.ndarray:
    """Po částech konstantní drift ~ N(0, 1); délka úseků je rovnoměrně náhodná v [min_len, max_len]."""
    min_len, max_len = int(min_len), int(max_len)
    if min_len < 1 or max_len < min_len:
        raise ValueError(f"Délka trendu musí splňovat 1 ≤ min ≤ max (min={min_len}, max={max_len}).")
    drift = np.empty(n)
    pos = 0
    while pos < n:
        length = int(rng.integers(min_len, max_len + 1))
        drift[pos : pos + length] = rng.standard_normal()
        pos += length
    return drift


def generate_ohlcv(cfg: GeneratorConfig | None = None) -> pd.DataFrame:
    """Vygeneruje OHLCV DataFrame s ``DatetimeIndex`` ``time`` (stejné sloupce jako ``read_mt4_csv``)."""
    cfg = cfg or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)
    time = trading_calendar(cfg.start, cfg.years, cfg.timeframe_minutes, cfg.skip_holidays)
    if cfg.annual_volatility <= 0:
        raise ValueError("Roční volatilita musí být kladná.")
    n = len(time)
    if n < 2:
        raise ValueError("Příliš krátké období – vznikly méně než 2 svíčky.")

    bars_per_year = TRADING_DAYS_PER_YEAR * 24 * 60 / cfg.timeframe_minutes
    bar_sigma = cfg.annual_volatility / np.sqrt(bars_per_year)

    hours = time.hour.to_numpy()
    if cfg.intraday_seasonality:
        season = _HOURLY_VOL[hours] / np.sqrt(np.mean(_HOURLY_VOL[hours] ** 2))
        volume_season = _HOURLY_VOLUME[hours] / _HOURLY_VOLUME.mean()
    else:
        season = np.ones(n)
        volume_season = np.ones(n)

    # Log-volatilita se omezí na ±MAX_LOG_VOL (faktor e^±3 ≈ 20×): při vysoké volatilitě volatility
    # a persistenci blízké 1 by jinak AR(1) proces ulétl a volatilita by byla většinu času ~0.
    log_vol = np.clip(_ar1(rng.standard_normal(n) * cfg.vol_of_vol, cfg.vol_persistence), -MAX_LOG_VOL, MAX_LOG_VOL)
    vol_factor = np.exp(log_vol)
    vol_factor /= np.sqrt(np.mean(vol_factor**2))
    sigma = bar_sigma * season * vol_factor  # směrodatná odchylka log-výnosu každé svíčky

    drift = _regime_drift(n, cfg.trend_min_bars, cfg.trend_max_bars, rng) * cfg.trend_strength * bar_sigma

    k = max(int(cfg.substeps), 1)
    steps = drift[:, None] / k + (sigma / np.sqrt(k))[:, None] * rng.standard_normal((n, k))

    # Víkendový gap: přičte se k otevření první svíčky po mezeře delší než jeden timeframe.
    gap = np.zeros(n)
    gaps = np.flatnonzero(np.diff(time.as_unit("s").asi8) > cfg.timeframe_minutes * 60) + 1
    gap[gaps] = rng.standard_normal(len(gaps)) * cfg.weekend_gap_sigma * bar_sigma

    bar_move = steps.sum(axis=1) + gap
    close_log = np.log(cfg.start_price) + np.cumsum(bar_move)
    open_log = close_log - bar_move + gap
    path = open_log[:, None] + np.cumsum(steps, axis=1)  # průběh uvnitř svíčky
    high_log = np.maximum(open_log, path.max(axis=1))
    low_log = np.minimum(open_log, path.min(axis=1))

    def price(x: np.ndarray) -> np.ndarray:
        return np.round(np.exp(x), cfg.digits)

    o, h, lo, c = price(open_log), price(high_log), price(low_log), price(close_log)
    h = np.maximum.reduce([h, o, c])
    lo = np.minimum.reduce([lo, o, c])

    activity = np.abs(path - np.concatenate([open_log[:, None], path[:, :-1]], axis=1)).sum(axis=1)
    # Aktivita se poměřuje typickou (ne lokální) volatilitou svíčky, takže divoká období a silné
    # trendy mají vyšší volume; omezení drží intenzitu v rozumných mezích.
    typical = bar_sigma * season * np.sqrt(k)
    lam = cfg.base_tick_volume * volume_season * np.clip(0.5 + 0.5 * activity / typical, 0.05, MAX_VOLUME_RATIO)
    volume = np.maximum(rng.poisson(lam), 1)

    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": volume}, index=time)
