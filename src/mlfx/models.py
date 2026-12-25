"""PyTorch modely nad okny featur tvaru (batch, window, features) a ztrátové funkce."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

MODEL_KINDS = ("mlp", "lstm", "transformer")
LOSSES = ("sharpe", "profit", "mse", "huber")
POSITION_LOSSES = ("sharpe", "profit")
"""Ztráty, u kterých je výstup sítě přímo pozice (signál ∈ (−1, 1)); u ostatních je to předpověď cíle."""


@dataclass
class ModelConfig:
    kind: str = "mlp"
    hidden: int = 128
    layers: int = 2
    dropout: float = 0.1
    heads: int = 4
    """Jen pro transformer."""

    def to_dict(self) -> dict:
        return asdict(self)


class MLP(nn.Module):
    """Plně propojená síť nad zploštělým oknem (nástupce původního Dense modelu v Kerasu)."""

    def __init__(self, window: int, n_features: int, cfg: ModelConfig):
        super().__init__()
        dims = [window * n_features] + [cfg.hidden] * cfg.layers
        blocks: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:], strict=True):
            blocks += [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU(), nn.Dropout(cfg.dropout)]
        self.body = nn.Sequential(nn.Flatten(), *blocks)
        self.head = nn.Linear(dims[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x)).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, window: int, n_features: int, cfg: ModelConfig):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            cfg.hidden,
            num_layers=cfg.layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class TransformerNet(nn.Module):
    """Malý Transformer encoder s učenými pozičními embeddingy a poolingem posledního kroku."""

    def __init__(self, window: int, n_features: int, cfg: ModelConfig):
        super().__init__()
        d_model = max(cfg.heads, (cfg.hidden // cfg.heads) * cfg.heads)
        self.inp = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, cfg.heads, dim_feedforward=2 * d_model, dropout=cfg.dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.inp(x) + self.pos)
        return self.head(h[:, -1]).squeeze(-1)


def build_model(window: int, n_features: int, cfg: ModelConfig) -> nn.Module:
    cls = {"mlp": MLP, "lstm": LSTMNet, "transformer": TransformerNet}.get(cfg.kind)
    if cls is None:
        raise ValueError(f"Neznámý model '{cfg.kind}', dostupné: {MODEL_KINDS}")
    return cls(window, n_features, cfg)


def output_to_signal(out: torch.Tensor, loss: str) -> torch.Tensor:
    """Výstup sítě → obchodní signál.

    U ztráty *profit* je signál ``softsign(out)`` ∈ (−1, 1) = velikost a směr pozice
    (jako původní výstupní aktivace ``softsign``). U regrese je signál předpověď cíle
    v jednotkách jeho směrodatné odchylky.
    """
    if loss == "sharpe":
        return torch.tanh(out)
    return nn.functional.softsign(out) if loss == "profit" else out


def softsign_profit_loss(out: torch.Tensor, y: torch.Tensor, cost: float) -> torch.Tensor:
    """−mean(y·pozice − cost·|pozice|), pozice = softsign(out).

    Přímo maximalizuje zisk; ``cost`` (dřív ``min_profit``) penalizuje velikost pozice,
    takže síť obchoduje, jen když čekaný pohyb převýší náklad. Jednotky: směrodatné
    odchylky cíle.
    """
    pos = nn.functional.softsign(out)
    return -(y * pos - cost * pos.abs()).mean()


def sharpe_loss(out: torch.Tensor, y: torch.Tensor, cost: float, size: torch.Tensor | None = None) -> torch.Tensor:
    """−Sharpe výnosů strategie po nákladech za obrat (Moody & Saffell 2001; Lim, Zohren & Roberts 2019).

    Dávka musí být **souvislá posloupnost** vzorků v čase, jinak by obrat neměl smysl.

    * signál = tanh(out) ∈ (−1, 1), skutečná pozice = signál · ``size`` (škálování volatilitou, jinak 1),
    * výnos vzorku R_t = signál_t · y_t − cost · |pozice_t − pozice_{t−1}|; ``y`` už obsahuje ``size``
      (výnos skutečné pozice), ``cost`` je polovina spreadu v jednotkách ``y`` – celý obchod tam a zpět
      tak stojí jeden spread, stejně jako v backtestu,
    * ztráta = −mean(R) / std(R): síť vyvažuje zisk, kolísání a obrat.
    """
    sig = torch.tanh(out)
    pos = sig if size is None else sig * size
    turnover = torch.zeros_like(pos)
    turnover[1:] = (pos[1:] - pos[:-1]).abs()
    r = sig * y - cost * turnover
    return -r.mean() / (r.std(unbiased=False) + 1e-8)


def compute_loss(
    out: torch.Tensor, y: torch.Tensor, loss: str, cost: float, size: torch.Tensor | None = None
) -> torch.Tensor:
    if loss == "sharpe":
        return sharpe_loss(out, y, cost, size)
    if loss == "profit":
        return softsign_profit_loss(out, y, cost)
    if loss == "mse":
        return nn.functional.mse_loss(out, y)
    if loss == "huber":
        return nn.functional.huber_loss(out, y)
    raise ValueError(f"Neznámá ztráta '{loss}', dostupné: {LOSSES}")
