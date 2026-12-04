"""Configuration loading. All tunable numbers live in YAML under config/ (CLAUDE.md §11)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "cqti.yaml"
RISK_LIMITS_FILE = REPO_ROOT / "config" / "risk_limits.yaml"


class ConfigError(RuntimeError):
    """Raised when configuration is missing or malformed."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config root must be a mapping: {p}")
    return data


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the main config (config/cqti.yaml by default)."""
    return load_yaml(path or DEFAULT_CONFIG)


def resolve_path(rel: str | Path) -> Path:
    """Resolve a config path relative to the repository root."""
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p
