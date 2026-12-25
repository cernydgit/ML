"""Cíle, chronologické rozdělení train/val/test a okna pro modely.

Oproti starému kódu:

* test (out-of-sample) se během tréninku vůbec nepoužije – early stopping běží na validaci,
  starý ``train_test_split_tail`` vracel jako trénovací sadu všechna data,
* vzorek patří do části jen tehdy, když i jeho cíl (budoucnost o ``horizon`` svíček) leží
  ve stejné části → žádný únik přes překrývající se cíle,
* standardizace featur a cíle se fituje jen na trénovací části.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TARGETS = ("return", "swing")


def make_target(close: np.ndarray, horizon: int, kind: str = "return") -> np.ndarray:
    """Cíl pro svíčku t (známý až po ``horizon`` svíčkách).

    * ``return`` – log(close[t+h] / close[t]); se ztrátou *profit* přímo zisk pozice,
    * ``swing`` – (max + min − 2·close[t]) / close[t] přes close[t..t+h], původní
      ``compute_target_difference``: kladný, když cena v okně spíš poroste.
    """
    close = np.asarray(close, dtype=np.float64)
    n = len(close)
    out = np.full(n, np.nan)
    if horizon < 1 or horizon >= n:
        return out
    if kind == "return":
        out[:-horizon] = np.log(close[horizon:] / close[:-horizon])
    elif kind == "swing":
        windows = np.lib.stride_tricks.sliding_window_view(close, horizon + 1)
        out[: n - horizon] = (windows.max(axis=1) + windows.min(axis=1) - 2 * windows[:, 0]) / windows[:, 0]
    else:
        raise ValueError(f"Neznámý cíl '{kind}', dostupné: {TARGETS}")
    return out


@dataclass
class Splits:
    """Hranice částí v indexech svíček: train = [0, train_end), val = [train_end, val_end), test = zbytek."""

    n: int
    train_end: int
    val_end: int

    @classmethod
    def from_fractions(cls, n: int, train_frac: float, val_frac: float) -> Splits:
        if not (0 < train_frac < 1 and 0 <= val_frac < 1 and train_frac + val_frac <= 1):
            raise ValueError("Podíly train/val musí být v (0, 1) a dohromady nejvýš 1.")
        train_end = int(n * train_frac)
        val_end = min(n, train_end + int(n * val_frac))
        return cls(n, train_end, val_end)

    def segment_of(self, idx: np.ndarray) -> np.ndarray:
        """Pro indexy svíček vrátí 'train' / 'val' / 'test'."""
        idx = np.asarray(idx)
        return np.where(idx < self.train_end, "train", np.where(idx < self.val_end, "val", "test"))

    def bounds(self, part: str) -> tuple[int, int]:
        return {"train": (0, self.train_end), "val": (self.train_end, self.val_end), "test": (self.val_end, self.n)}[
            part
        ]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Standardizer:
        with warnings.catch_warnings():  # sloupec samých NaN (např. dlouhý warmup) → mean 0, std 1
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(x, axis=0)
            std = np.nanstd(x, axis=0)
        mean = np.nan_to_num(mean, nan=0.0)
        std = np.where(np.nan_to_num(std, nan=0.0) > 1e-12, std, 1.0)
        return cls(mean, std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def to_dict(self) -> dict:
        return {"mean": np.atleast_1d(self.mean).tolist(), "std": np.atleast_1d(self.std).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> Standardizer:
        return cls(np.asarray(d["mean"], dtype=float), np.asarray(d["std"], dtype=float))


def window_valid_mask(features: np.ndarray, window: int) -> np.ndarray:
    """``mask[t]`` je True, když okno featur [t-window+1, t] existuje a neobsahuje NaN."""
    bad = np.isnan(features).any(axis=1).astype(np.int64)
    csum = np.concatenate([[0], np.cumsum(bad)])
    n = len(features)
    mask = np.zeros(n, dtype=bool)
    if n >= window:
        t = np.arange(window - 1, n)
        mask[t] = (csum[t + 1] - csum[t + 1 - window]) == 0
    return mask


def ewma_volatility(close: np.ndarray, span: int) -> np.ndarray:
    """Kauzální odhad směrodatné odchylky 1svíčkového log-výnosu (EWMA): hodnota v t používá jen data do close[t]."""
    close = np.asarray(close, dtype=np.float64)
    r = np.diff(np.log(close), prepend=np.nan)
    var = pd.Series(r * r).ewm(span=max(int(span), 2), min_periods=max(int(span) // 2, 2)).mean().to_numpy()
    return np.sqrt(var)


VOL_FACTOR_CAP = 3.0


def vol_factor(sigma: np.ndarray, sigma_ref: float, cap: float = VOL_FACTOR_CAP) -> np.ndarray:
    """Násobek velikosti pozice σ_ref / σ_t (v klidu větší, v divokém trhu menší), omezený na [0, cap]."""
    with np.errstate(divide="ignore", invalid="ignore"):
        f = sigma_ref / np.asarray(sigma, dtype=np.float64)
    return np.clip(np.where(np.isfinite(f), f, np.nan), 0.0, cap)


def sample_indices(
    valid: np.ndarray, target: np.ndarray, splits: Splits, part: str, horizon: int, stride: int = 1
) -> np.ndarray:
    """Indexy svíček (konců oken) pro danou část; cíl musí ležet celý uvnitř části.

    ``stride`` > 1 bere jen každou ``stride``-tou svíčku – se ``stride = horizon`` se cíle sousedních
    vzorků nepřekrývají a vzorky jsou (skoro) nezávislé.
    """
    lo, hi = splits.bounds(part)
    t = np.arange(lo, max(lo, hi - horizon), max(int(stride), 1))
    t = t[valid[t]]
    return t[~np.isnan(target[t])]


def prepare_arrays(
    features: pd.DataFrame,
    target: np.ndarray,
    splits: Splits,
    window: int,
    horizon: int,
    scaler: Standardizer | None = None,
    target_scale: float | None = None,
    stride: int = 1,
) -> dict:
    """Standardizuje featury a cíl (statistiky jen z train části) a vrátí indexy vzorků pro části."""
    x = features.to_numpy(dtype=np.float64)
    if scaler is None:
        scaler = Standardizer.fit(x[: splits.train_end])
    xs = scaler.transform(x)
    valid = window_valid_mask(xs, window)
    idx = {p: sample_indices(valid, target, splits, p, horizon, stride) for p in ("train", "val", "test")}
    if target_scale is None:
        tr = target[idx["train"]]
        target_scale = float(np.std(tr)) if len(tr) > 1 and np.std(tr) > 0 else 1.0
    return {
        "x": np.nan_to_num(xs, nan=0.0).astype(np.float32),
        "y": (np.nan_to_num(target, nan=0.0) / target_scale).astype(np.float32),
        "valid": valid,
        "idx": idx,
        "scaler": scaler,
        "target_scale": target_scale,
    }
