"""Follow-up controllers, designed after the Phase 4 results (see docs/plan.md, Phase 5).

The Phase 4 Q-learning controller learned to raise the difficulty but rarely lowered it. Its band reward
pays +1 inside the band and 0 anywhere outside it, so backing off from a failing level earns nothing
unless the easier level lands inside the band, and the switch penalty made staying strictly better. These
controllers test three answers:

* ``QLearningV2Controller``: the same band objective with a graded reward (a penalty proportional to the
  distance outside the band), relative actions (easier / stay / harder) over 9 level-free states, and
  optimistic initial values so that every move gets tried.
* ``LearningProgressController``: a teacher in the style of Matiisen et al. (2017). It picks the level
  where the player's score is changing fastest (absolute learning progress, smoothed per level) rather
  than aiming at a fixed band.
* ``RandomLevelController``: a uniformly random level per window, which controls for "variety" alone.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from flappy_dda.difficulty.base import LEVELS, Window, WindowedController, easier, harder

MOVES = ("easier", "stay", "harder")
PERF = ("below", "inside", "above")
TREND = ("down", "flat", "up")


class QLearningV2Controller(WindowedController):
    """Band-tracking Q-learner with a graded reward, relative actions and optimistic initialisation.

    State (9): performance bucket (below / inside / above the band) x trend (down / flat / up versus
    the previous window at the same level). Actions (3): easier / stay / harder (clamped at the ends).
    Reward for a window: +``band_reward`` inside the band; otherwise minus the relative distance outside it,
    capped at 1 (below: (low - mean) / low; above: (mean - high) / high); plus ``progress_weight`` times the
    change since the previous window at that level divided by ``high``; minus ``switch_penalty`` if the
    level changed.
    """

    def __init__(self, low: float, high: float, window: int = 5, start_level: str = "easy", alpha: float = 0.2,
                 gamma: float = 0.9, epsilon: float = 0.1, band_reward: float = 1.0, progress_weight: float = 1.0,
                 switch_penalty: float = 0.0, trend_tolerance: float = 1.0, q_init: float = 2.0, seed: int = 0):
        super().__init__(window, start_level)
        if not 0 < low < high:
            raise ValueError("need 0 < low < high")
        self.low, self.high = low, high
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.band_reward, self.progress_weight, self.switch_penalty = band_reward, progress_weight, switch_penalty
        self.trend_tolerance = trend_tolerance
        self.rng = np.random.default_rng(seed)
        self.q = np.full((len(PERF), len(TREND), len(MOVES)), float(q_init))
        self._prev: tuple[tuple[int, int], int] | None = None
        self.last_reward = 0.0

    def perf_bucket(self, mean: float) -> int:
        return 0 if mean < self.low else 2 if mean > self.high else 1

    def delta(self, idx: int) -> float:
        w = self.history[idx]
        prev = self.previous_at(w.level, idx)
        return 0.0 if prev is None else w.mean_pipes - prev.mean_pipes

    def state_of(self, idx: int) -> tuple[int, int]:
        d = self.delta(idx)
        trend = 2 if d > self.trend_tolerance else 0 if d < -self.trend_tolerance else 1
        return self.perf_bucket(self.history[idx].mean_pipes), trend

    def band_term(self, mean: float) -> float:
        if mean < self.low:
            return -min(1.0, (self.low - mean) / self.low)
        if mean > self.high:
            return -min(1.0, (mean - self.high) / self.high)
        return self.band_reward

    def reward_of(self, idx: int) -> float:
        w = self.history[idx]
        r = self.band_term(w.mean_pipes) + self.progress_weight * self.delta(idx) / self.high
        if idx > 0 and self.history[idx - 1].level != w.level:
            r -= self.switch_penalty
        return r

    def decide(self, window: Window) -> str:
        idx = len(self.history) - 1
        state = self.state_of(idx)
        if self._prev is not None:
            ps, pa = self._prev
            r = self.reward_of(idx)
            target = r + self.gamma * self.q[state].max()
            self.q[ps + (pa,)] += self.alpha * (target - self.q[ps + (pa,)])
            self.last_reward = r
        if self.rng.random() < self.epsilon:
            action = int(self.rng.integers(len(MOVES)))
        else:
            qs = self.q[state]
            action = int(self.rng.choice(np.flatnonzero(qs == qs.max())))
        self._prev = (state, action)
        return {0: easier, 1: lambda lv: lv, 2: harder}[action](window.level)

    def log_fields(self) -> dict[str, Any]:
        return {**super().log_fields(), "ctrl_reward": round(self.last_reward, 4)}

    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "q": self.q.tolist(),
                "axes": {"perf": PERF, "trend": TREND, "action": MOVES}}


class LearningProgressController(WindowedController):
    """Pick the level where the player's (log) score is changing fastest.

    After each window at level L, the learning progress is the change in log(1 + mean pipes) since the
    previous window at L. A per-level estimate is smoothed exponentially (``alpha``). The next level is
    the one with the largest absolute estimate (forgetting counts as progress to recover), with
    probability ``epsilon`` of a uniformly random level; levels not yet visited are tried first. The log
    scale stops Easy, whose scores swing between 0 and 100+, from dominating through noise.
    """

    def __init__(self, window: int = 5, start_level: str = "easy", alpha: float = 0.3, epsilon: float = 0.1,
                 seed: int = 0, **_ignored: Any):
        super().__init__(window, start_level)
        self.alpha, self.epsilon = alpha, epsilon
        self.rng = np.random.default_rng(seed)
        self.lp = {lv: 0.0 for lv in LEVELS}
        self.last_score: dict[str, float] = {}
        self.last_reward = 0.0

    def decide(self, window: Window) -> str:
        score = math.log1p(window.mean_pipes)
        prev = self.last_score.get(window.level)
        progress = 0.0 if prev is None else score - prev
        self.last_score[window.level] = score
        self.lp[window.level] += self.alpha * (progress - self.lp[window.level])
        self.last_reward = progress
        unvisited = [lv for lv in LEVELS if lv not in self.last_score]
        if unvisited:
            return unvisited[0]
        if self.rng.random() < self.epsilon:
            return LEVELS[int(self.rng.integers(len(LEVELS)))]
        mags = np.array([abs(self.lp[lv]) for lv in LEVELS])
        return LEVELS[int(self.rng.choice(np.flatnonzero(mags == mags.max())))]

    def log_fields(self) -> dict[str, Any]:
        return {**super().log_fields(), "ctrl_reward": round(self.last_reward, 4)}

    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "learning_progress": dict(self.lp), "last_score": dict(self.last_score)}


class RandomLevelController(WindowedController):
    """A uniformly random level for every window (controls for variety without adaptation)."""

    def __init__(self, window: int = 5, start_level: str = "easy", seed: int = 0, **_ignored: Any):
        super().__init__(window, start_level)
        self.rng = np.random.default_rng(seed)

    def decide(self, window: Window) -> str:
        return LEVELS[int(self.rng.integers(len(LEVELS)))]


class TargetProgressController(WindowedController):
    """Pick the level whose practice most improves the player's greedy score on a *target* level.

    After each window at level L, the player is probed: a few greedy episodes on the target level with fixed
    probe seeds (disjoint from training and evaluation seeds, not trained on and not counted in the frame
    budget). The reward credited to L is the change in log(1 + mean probe pipes) since the previous probe. Each
    level's value is an exponential average of its rewards (``alpha``); the next level is the argmax, with
    probability ``epsilon`` of a uniformly random level. Values start at ``q_init`` (optimistic), so every
    level gets tried early. The probe function is supplied by the training loop through ``set_probe``.

    Unlike the other controllers, this one gets information beyond the training episodes: the probe scores.
    """

    def __init__(self, target: str = "medium", window: int = 5, start_level: str = "easy", alpha: float = 0.3,
                 epsilon: float = 0.1, q_init: float = 0.1, probe_seeds: int = 8, probe_max_pipes: int = 30,
                 seed: int = 0, **_ignored: Any):
        super().__init__(window, start_level)
        if target not in LEVELS:
            raise ValueError(f"target must be one of {LEVELS}")
        self.target, self.alpha, self.epsilon = target, alpha, epsilon
        self.probe_seeds, self.probe_max_pipes = probe_seeds, probe_max_pipes
        self.rng = np.random.default_rng(seed)
        self.value = {lv: float(q_init) for lv in LEVELS}
        self.probe = None
        self.last_score: float | None = None
        self.last_probe = float("nan")
        self.last_reward = 0.0

    def set_probe(self, fn) -> None:
        """``fn()`` returns the greedy player's mean pipes on the target level over the probe seeds."""
        self.probe = fn

    def decide(self, window: Window) -> str:
        if self.probe is None:
            raise RuntimeError("TargetProgressController needs set_probe() before training")
        self.last_probe = float(self.probe())
        score = math.log1p(self.last_probe)
        if self.last_score is not None:
            self.last_reward = score - self.last_score
            self.value[window.level] += self.alpha * (self.last_reward - self.value[window.level])
        self.last_score = score
        if self.rng.random() < self.epsilon:
            return LEVELS[int(self.rng.integers(len(LEVELS)))]
        vals = np.array([self.value[lv] for lv in LEVELS])
        return LEVELS[int(self.rng.choice(np.flatnonzero(vals == vals.max())))]

    def log_fields(self) -> dict[str, Any]:
        return {**super().log_fields(), "ctrl_reward": round(self.last_reward, 4),
                "ctrl_probe": round(self.last_probe, 3)}

    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "value": dict(self.value), "target": self.target}
