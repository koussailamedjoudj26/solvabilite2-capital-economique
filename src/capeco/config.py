"""Lecture de la configuration YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Charge la configuration du projet."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve_path(config: dict[str, Any], key: str) -> Path:
    """Renvoie un dossier du projet en le créant au besoin."""
    path = Path(config["paths"][key])
    path = path if path.is_absolute() else ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    return path
