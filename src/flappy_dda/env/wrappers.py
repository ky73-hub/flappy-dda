"""Agent-interface wrappers. These change how often the agent acts, never the game mechanics."""

from __future__ import annotations

import gymnasium as gym

from flappy_dda.env.flappy_env import NOOP


class ActionRepeat(gym.Wrapper):
    """The agent decides once every ``k`` frames.

    The chosen action is applied on the first frame and NOOP on the remaining k-1 frames, so a
    flap is still exactly one flap (repeating FLAP would reset velocity again and jump higher).
    Rewards are summed; the step stops early if the episode ends. Attribute access falls through
    to the wrapped env (e.g. ``difficulty``, ``game_state()``).
    """

    def __init__(self, env: gym.Env, k: int):
        super().__init__(env)
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k

    def step(self, action):
        total = 0.0
        for i in range(self.k):
            obs, reward, terminated, truncated, info = self.env.step(action if i == 0 else NOOP)
            total += reward
            if terminated or truncated:
                break
        return obs, total, terminated, truncated, info

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.env, name)
