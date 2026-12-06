"""YAML config loading and env construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from flappy_dda.env.flappy_env import DifficultyParams, FlappyEnv, GameConfig, RewardConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
DEFAULT_PRESETS = REPO_ROOT / "configs" / "presets.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    return load_yaml(path)


def load_presets(path: str | Path = DEFAULT_PRESETS) -> dict[str, DifficultyParams]:
    """Load the Easy/Medium/Hard presets. Raises if any value is still unset."""
    raw = load_yaml(path)
    presets = {}
    for name, vals in raw.items():
        missing = [k for k, v in (vals or {}).items() if v is None]
        if missing:
            raise ValueError(f"Preset {name!r} has unset values {missing} in {path}")
        presets[name] = DifficultyParams.from_dict(vals, name=name)
    return presets


def make_env(cfg: dict[str, Any], render_mode: str | None = None) -> FlappyEnv:
    """Build an env from a config dict with optional ``game``, ``rewards``, ``difficulty`` sections."""
    diff = dict(cfg.get("difficulty") or {})
    return FlappyEnv(
        game=GameConfig.from_dict(cfg.get("game")),
        rewards=RewardConfig.from_dict(cfg.get("rewards")),
        difficulty=DifficultyParams.from_dict(diff, name=diff.pop("name", "config")) if diff else None,
        render_mode=render_mode,
    )
