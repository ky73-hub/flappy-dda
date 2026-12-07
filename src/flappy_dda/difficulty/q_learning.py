"""Tabular Q-learning difficulty controller.

State (27 values): (current level, performance bucket, trend)
  * level        - easy / medium / hard, the level of the window that just ended
  * performance  - mean pipes in that window: below / inside / above the target band [low, high]
  * trend        - change versus the previous window *at the same level*: down / flat / up
                   (|change| < ``trend_tolerance`` counts as flat; no earlier window -> flat)
Actions (3): play the next window at easy / medium / hard.

Reward for the window that just ended (credited to the action that chose its level):
  + ``band_reward``  if its mean pipes fell inside the target band (moderately challenging)
  + ``progress_weight`` * (mean pipes - previous mean at the same level) / ``high``  (learning progress)
  - ``switch_penalty``  if that window's level differed from the one before it
A controller rewarded for raw survival would learn to pick Easy forever; here Easy stops paying
once the player clears it comfortably (performance rises above the band).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from flappy_dda.difficulty.base import LEVELS, Window, WindowedController

PERF = ("below", "inside", "above")
TREND = ("down", "flat", "up")


class QLearningController(WindowedController):
    def __init__(
        self,
        low: float,
        high: float,
        window: int = 10,
        start_level: str = "easy",
        alpha: float = 0.2,
        gamma: float = 0.9,
        epsilon: float = 0.1,
        band_reward: float = 1.0,
        progress_weight: float = 1.0,
        switch_penalty: float = 0.1,
        trend_tolerance: float = 1.0,
        seed: int = 0,
    ):
        super().__init__(window, start_level)
        if not low < high:
            raise ValueError("need low < high")
        self.low, self.high = low, high
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.band_reward, self.progress_weight, self.switch_penalty = band_reward, progress_weight, switch_penalty
        self.trend_tolerance = trend_tolerance
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((len(LEVELS), len(PERF), len(TREND), len(LEVELS)))
        self._prev: tuple[tuple[int, int, int], int] | None = None  # (state, action) awaiting reward
        self.last_reward = 0.0
        self.total_reward = 0.0

    # ------------------------------------------------------------ pieces

    def perf_bucket(self, mean_pipes: float) -> int:
        if mean_pipes < self.low:
            return 0
        if mean_pipes > self.high:
            return 2
        return 1

    def trend(self, idx: int) -> tuple[int, float]:
        """Trend bucket and raw change for history[idx] versus the previous window at its level."""
        w = self.history[idx]
        prev = self.previous_at(w.level, idx)
        if prev is None:
            return 1, 0.0
        delta = w.mean_pipes - prev.mean_pipes
        if delta > self.trend_tolerance:
            return 2, delta
        if delta < -self.trend_tolerance:
            return 0, delta
        return 1, delta

    def state_of(self, idx: int) -> tuple[int, int, int]:
        w = self.history[idx]
        return LEVELS.index(w.level), self.perf_bucket(w.mean_pipes), self.trend(idx)[0]

    def reward_of(self, idx: int) -> float:
        w = self.history[idx]
        r = self.band_reward * float(self.low <= w.mean_pipes <= self.high)
        r += self.progress_weight * self.trend(idx)[1] / self.high
        if idx > 0 and self.history[idx - 1].level != w.level:
            r -= self.switch_penalty
        return r

    # ------------------------------------------------------------ decision

    def decide(self, window: Window) -> str:
        idx = len(self.history) - 1
        state = self.state_of(idx)
        if self._prev is not None:
            prev_state, prev_action = self._prev
            r = self.reward_of(idx)
            target = r + self.gamma * self.q[state].max()
            self.q[prev_state + (prev_action,)] += self.alpha * (target - self.q[prev_state + (prev_action,)])
            self.last_reward = r
            self.total_reward += r
        if self.rng.random() < self.epsilon:
            action = int(self.rng.integers(len(LEVELS)))
        else:
            qs = self.q[state]
            action = int(self.rng.choice(np.flatnonzero(qs == qs.max())))  # random tie-break
        self._prev = (state, action)
        return LEVELS[action]

    # ------------------------------------------------------------ logging

    def log_fields(self) -> dict[str, Any]:
        return {**super().log_fields(), "ctrl_reward": round(self.last_reward, 4)}

    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "q": self.q.tolist(), "total_reward": self.total_reward,
                "axes": {"level": LEVELS, "perf": PERF, "trend": TREND, "action": LEVELS}}
