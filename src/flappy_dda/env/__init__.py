"""Flappy Bird-style environment, state features, and the Easy/Medium/Hard pipe-spacing presets.

Only the vertical pipe opening and horizontal pipe spacing vary across presets;
speed, gravity, and flap strength stay fixed. Difficulty changes only between episodes.
"""

from flappy_dda.env.flappy_env import (
    DEFAULT_DIFFICULTY,
    FLAP,
    NOOP,
    DifficultyParams,
    FlappyEnv,
    GameConfig,
    RewardConfig,
)

__all__ = [
    "DEFAULT_DIFFICULTY",
    "FLAP",
    "NOOP",
    "DifficultyParams",
    "FlappyEnv",
    "GameConfig",
    "RewardConfig",
]
