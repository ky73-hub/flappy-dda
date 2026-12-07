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


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def apply_overrides(cfg: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``section.key=value`` overrides; values are parsed as YAML (so 0.1, true, null work)."""
    for item in overrides:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"Override {item!r} must look like section.key=value")
        node: dict[str, Any] = {}
        leaf = node
        parts = key.split(".")
        for part in parts[:-1]:
            leaf[part] = {}
            leaf = leaf[part]
        leaf[parts[-1]] = yaml.safe_load(raw)
        cfg = deep_merge(cfg, node)
    return cfg


def load_config(path: str | Path = DEFAULT_CONFIG, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML config. A top-level ``base:`` key names a config (relative to this file) to inherit from."""
    path = Path(path)
    cfg = load_yaml(path)
    base = cfg.pop("base", None)
    if base is not None:
        cfg = deep_merge(load_config(path.parent / base), cfg)
    return apply_overrides(cfg, overrides or [])


def load_presets(path: str | Path | None = DEFAULT_PRESETS) -> dict[str, DifficultyParams]:
    """Load the Easy/Medium/Hard presets. Raises if any value is still unset.

    ``path`` may be relative to the repository root (as stored in run configs); None means the default file.
    """
    path = Path(path) if path is not None else DEFAULT_PRESETS
    if not path.is_absolute():
        path = REPO_ROOT / path
    raw = load_yaml(path)
    presets = {}
    for name, vals in raw.items():
        missing = [k for k, v in (vals or {}).items() if v is None]
        if missing:
            raise ValueError(f"Preset {name!r} has unset values {missing} in {path}")
        presets[name] = DifficultyParams.from_dict(vals, name=name)
    return presets


def make_env(cfg: dict[str, Any], render_mode: str | None = None) -> FlappyEnv:
    """Build an env from a config dict with optional ``game``, ``rewards``, ``difficulty`` sections.

    ``agent.action_repeat`` (default 1) wraps the env so the agent decides every k frames; it is
    part of the agent interface and applies to training and evaluation alike.
    """
    diff = dict(cfg.get("difficulty") or {})
    env = FlappyEnv(
        game=GameConfig.from_dict(cfg.get("game")),
        rewards=RewardConfig.from_dict(cfg.get("rewards")),
        difficulty=DifficultyParams.from_dict(diff, name=diff.pop("name", "config")) if diff else None,
        render_mode=render_mode,
    )
    agent_cfg = dict(cfg.get("agent") or {})
    unknown = set(agent_cfg) - {"action_repeat"}
    if unknown:
        raise ValueError(f"Unknown agent keys: {sorted(unknown)}")
    k = int(agent_cfg.get("action_repeat", 1))
    if k > 1:
        from flappy_dda.env.wrappers import ActionRepeat

        return ActionRepeat(env, k)  # type: ignore[return-value]
    return env
