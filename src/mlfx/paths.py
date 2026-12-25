"""Výchozí adresáře projektu. Kořen lze přepsat proměnnou prostředí ``MLFX_HOME``."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    env = os.environ.get("MLFX_HOME")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


def symbols_dir() -> Path:
    return project_root() / "data" / "symbols"


def models_dir() -> Path:
    return project_root() / "models"


def reports_dir() -> Path:
    return project_root() / "reports"


def list_symbol_files() -> list[Path]:
    d = symbols_dir()
    return sorted(d.glob("*.csv")) if d.exists() else []


def list_model_dirs() -> list[Path]:
    d = models_dir()
    if not d.exists():
        return []
    dirs = [p for p in d.iterdir() if (p / "meta.json").exists()]
    return sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)
