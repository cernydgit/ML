"""Trénink modelu, uložení/načtení a predikce signálu pro celou řadu."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .dataset import TARGETS, Splits, Standardizer, make_target, prepare_arrays, window_valid_mask
from .features import DEFAULT_FEATURES, compute_features, parse_features
from .models import LOSSES, ModelConfig, build_model, compute_loss, output_to_signal
from .mt4 import read_mt4_csv


@dataclass
class TrainConfig:
    symbol_file: str = ""
    features: list[str] = field(default_factory=lambda: list(DEFAULT_FEATURES))
    window: int = 32
    horizon: int = 8
    target: str = "return"
    loss: str = "profit"
    cost: float = 0.05
    """Penalizace velikosti pozice u ztráty *profit* (v jednotkách odchylky cíle)."""
    model: ModelConfig = field(default_factory=ModelConfig)
    epochs: int = 40
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    train_frac: float = 0.6
    val_frac: float = 0.2
    max_bars: int = 0
    """Použít jen posledních N svíček (0 = všechny)."""
    seed: int = 0
    device: str = "auto"

    def validate(self) -> None:
        if self.window < 1 or self.horizon < 1:
            raise ValueError("window i horizon musí být ≥ 1.")
        if self.target not in TARGETS:
            raise ValueError(f"target musí být jeden z {TARGETS}")
        if self.loss not in LOSSES:
            raise ValueError(f"loss musí být jeden z {LOSSES}")
        parse_features(self.features)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["model"] = self.model.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        d = dict(d)
        d["model"] = ModelConfig(**d.get("model", {}))
        return cls(**d)


@dataclass
class EpochStats:
    epoch: int
    train_loss: float
    val_loss: float
    val_hit_rate: float
    """Podíl vzorků validace, kde se znaménko signálu shoduje se znaménkem cíle."""
    val_edge: float
    """Průměr y·signál na validaci (kladné = model v průměru stojí na správné straně)."""
    lr: float
    seconds: float
    best: bool = False


@dataclass
class TrainResult:
    model: torch.nn.Module
    meta: dict
    history: list[EpochStats]
    model_dir: Path | None = None


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_bars(symbol_file: str | Path, max_bars: int = 0) -> pd.DataFrame:
    df = read_mt4_csv(symbol_file)
    return df.iloc[-max_bars:] if max_bars and max_bars < len(df) else df


def _batches(idx: np.ndarray, batch_size: int, shuffle: bool, rng: np.random.Generator):
    order = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(order), batch_size):
        yield order[i : i + batch_size]


def _gather(windows: torch.Tensor, t: np.ndarray, window: int, device: torch.device) -> torch.Tensor:
    """Okna končící svíčkami ``t``: (B, window, F). ``windows`` je ``x.unfold(0, window, 1)``."""
    ti = torch.as_tensor(t - (window - 1), device=device)
    return windows[ti].transpose(1, 2)


def train(
    cfg: TrainConfig,
    df: pd.DataFrame | None = None,
    on_epoch: Callable[[EpochStats], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> TrainResult:
    """Natrénuje model. ``on_epoch`` dostává průběžné statistiky (pro živý graf ve webovém UI)."""
    cfg.validate()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = resolve_device(cfg.device)

    if df is None:
        df = load_bars(cfg.symbol_file, cfg.max_bars)
    elif cfg.max_bars and cfg.max_bars < len(df):
        df = df.iloc[-cfg.max_bars :]

    specs = parse_features(cfg.features)
    feats = compute_features(df, specs)
    target = make_target(df["close"].to_numpy(), cfg.horizon, cfg.target)
    splits = Splits.from_fractions(len(df), cfg.train_frac, cfg.val_frac)
    arr = prepare_arrays(feats, target, splits, cfg.window, cfg.horizon)
    idx_train, idx_val = arr["idx"]["train"], arr["idx"]["val"]
    if len(idx_train) < 10 or len(idx_val) < 10:
        raise ValueError(
            f"Málo vzorků (train {len(idx_train)}, val {len(idx_val)}). Zvětši data nebo zmenši okno/warmup."
        )

    x = torch.from_numpy(arr["x"]).to(device)
    y = torch.from_numpy(arr["y"]).to(device)
    windows = x.unfold(0, cfg.window, 1)  # (n-window+1, F, window), jen pohled bez kopie

    model = build_model(cfg.window, x.shape[1], cfg.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, cfg.patience // 3))

    history: list[EpochStats] = []
    best_loss, best_state, best_epoch, bad = math.inf, None, 0, 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        for bt in _batches(idx_train, cfg.batch_size, True, rng):
            xb, yb = _gather(windows, bt, cfg.window, device), y[torch.as_tensor(bt, device=device)]
            loss = compute_loss(model(xb), yb, cfg.loss, cfg.cost)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(bt)
            count += len(bt)

        val_loss, hit, edge = _evaluate(model, windows, y, idx_val, cfg, device)
        sched.step(val_loss)
        improved = val_loss < best_loss - 1e-6
        if improved:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        stats = EpochStats(
            epoch, total / max(count, 1), val_loss, hit, edge, opt.param_groups[0]["lr"],
            time.perf_counter() - t0, improved,
        )  # fmt: skip
        history.append(stats)
        if on_epoch:
            on_epoch(stats)
        if bad >= cfg.patience or (should_stop and should_stop()):
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        "feature_columns": list(feats.columns),
        "scaler": arr["scaler"].to_dict(),
        "target_scale": arr["target_scale"],
        "splits": splits.to_dict(),
        "split_times": {
            "start": str(df.index[0]),
            "train_end": str(df.index[min(splits.train_end, len(df) - 1)]),
            "val_end": str(df.index[min(splits.val_end, len(df) - 1)]),
            "end": str(df.index[-1]),
        },
        "samples": {k: int(len(v)) for k, v in arr["idx"].items()},
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "device": str(device),
        "history": [asdict(h) for h in history],
    }
    return TrainResult(model, meta, history)


@torch.no_grad()
def _evaluate(model, windows, y, idx, cfg: TrainConfig, device) -> tuple[float, float, float]:
    model.eval()
    total, hits, edge, count = 0.0, 0.0, 0.0, 0
    for bt in _batches(idx, cfg.batch_size * 4, False, np.random.default_rng()):
        out = model(_gather(windows, bt, cfg.window, device))
        yb = y[torch.as_tensor(bt, device=device)]
        total += compute_loss(out, yb, cfg.loss, cfg.cost).item() * len(bt)
        sig = output_to_signal(out, cfg.loss)
        hits += (torch.sign(sig) == torch.sign(yb)).float().sum().item()
        edge += (yb * sig).sum().item()
        count += len(bt)
    return total / count, hits / count, edge / count


# --------------------------------------------------------------------------- ukládání


def save_model(result: TrainResult, directory: str | Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(result.model.state_dict(), directory / "model.pt")
    (directory / "meta.json").write_text(json.dumps(result.meta, indent=2, ensure_ascii=False), encoding="utf-8")
    result.model_dir = directory
    return directory


def load_model(directory: str | Path, device: str = "auto") -> tuple[torch.nn.Module, dict]:
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    cfg = TrainConfig.from_dict(meta["config"])
    dev = resolve_device(device)
    model = build_model(cfg.window, len(meta["feature_columns"]), cfg.model).to(dev)
    model.load_state_dict(torch.load(directory / "model.pt", map_location=dev, weights_only=True))
    model.eval()
    return model, meta


@torch.no_grad()
def predict_signal(model: torch.nn.Module, meta: dict, df: pd.DataFrame, batch_size: int = 8192) -> np.ndarray:
    """Signál modelu pro každou svíčku ``df`` (NaN tam, kde ještě není celé okno featur).

    Signál na svíčce t vychází jen z dat do close[t] včetně; backtest podle něj jedná
    až na open[t+1].
    """
    cfg = TrainConfig.from_dict(meta["config"])
    feats = compute_features(df, parse_features(cfg.features))
    if list(feats.columns) != meta["feature_columns"]:
        raise ValueError("Featury dat neodpovídají modelu.")
    scaler = Standardizer.from_dict(meta["scaler"])
    xs = scaler.transform(feats.to_numpy(dtype=np.float64))
    valid = window_valid_mask(xs, cfg.window)
    t_all = np.flatnonzero(valid)
    device = next(model.parameters()).device
    windows = torch.from_numpy(np.nan_to_num(xs).astype(np.float32)).to(device).unfold(0, cfg.window, 1)
    signal = np.full(len(df), np.nan)
    for i in range(0, len(t_all), batch_size):
        bt = t_all[i : i + batch_size]
        out = model(_gather(windows, bt, cfg.window, device))
        signal[bt] = output_to_signal(out, cfg.loss).float().cpu().numpy()
    return signal
