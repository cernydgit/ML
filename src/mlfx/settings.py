"""Lokální uložení parametrů stránek mezi spuštěními (JSON v ``<kořen projektu>/settings/``)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .paths import project_root


def settings_dir() -> Path:
    return project_root() / "settings"


def settings_path(name: str) -> Path:
    return settings_dir() / f"{name}.json"


def _coerce(value: Any, default: Any) -> Any:
    """Vrátí uloženou hodnotu, pokud typem sedí k výchozí; jinak výchozí (soubor mohl být ručně upraven)."""
    if default is None:
        return value if value is None or (isinstance(value, int | float) and not isinstance(value, bool)) else default
    if isinstance(default, bool):
        return value if isinstance(value, bool) else default
    if isinstance(default, int | float):
        if isinstance(value, int | float) and not isinstance(value, bool):
            return type(default)(value)
        return default
    if isinstance(default, str):
        return value if isinstance(value, str) else default
    if isinstance(default, list):
        return value if isinstance(value, list) and all(isinstance(v, str) for v in value) else default
    return value


def load_settings(name: str, defaults: dict[str, Any], nullable: Iterable[str] = ()) -> dict[str, Any]:
    """Výchozí hodnoty přepsané uloženými. Neznámé klíče a poškozený soubor se ignorují.

    ``nullable`` – klíče, u kterých je uložené ``None`` platná hodnota (např. seed = náhodný).
    """
    nullable = set(nullable)
    try:
        saved = json.loads(settings_path(name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    return {
        k: (None if k in nullable and saved[k] is None else _coerce(saved[k], d)) if k in saved else d
        for k, d in defaults.items()
    }


def save_settings(name: str, values: dict[str, Any]) -> Path:
    """Atomicky zapíše nastavení (přes dočasný soubor, ať se při pádu neuloží půlka)."""
    path = settings_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def reset_settings(name: str) -> None:
    settings_path(name).unlink(missing_ok=True)
