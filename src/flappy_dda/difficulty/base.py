"""Shared machinery for difficulty controllers.

A controller is asked ``select()`` before every training episode and told ``observe(record)``
after it (``record`` is the episode row the training loop logs, including ``pipes_cleared``
and ``difficulty``). Adaptive controllers decide only at the end of a *window* of episodes,
so the difficulty never changes mid-episode and each decision sees a less noisy summary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

LEVELS = ("easy", "medium", "hard")


@dataclass
class Window:
    """Summary of one decision window: every episode in it used the same ``level``."""

    level: str
    mean_pipes: float
    episodes: int
    steps: int


class WindowedController:
    """Collects episodes into windows of ``window`` episodes and calls ``decide`` after each."""

    def __init__(self, window: int = 10, start_level: str = "easy"):
        if start_level not in LEVELS:
            raise ValueError(f"start_level must be one of {LEVELS}")
        self.window = window
        self.level = start_level
        self._pipes: list[int] = []
        self._steps = 0
        self.history: list[Window] = []
        self.switches = 0
        self.decisions = 0

    def select(self) -> str:
        return self.level

    def observe(self, episode: dict[str, Any]) -> None:
        if episode["difficulty"] != self.level:
            raise RuntimeError("controller received an episode played at a different level")
        self._pipes.append(int(episode["pipes_cleared"]))
        self._steps += int(episode["steps"])
        if len(self._pipes) >= self.window:
            w = Window(self.level, sum(self._pipes) / len(self._pipes), len(self._pipes), self._steps)
            self.history.append(w)
            self._pipes, self._steps = [], 0
            new_level = self.decide(w)
            if new_level not in LEVELS:
                raise ValueError(f"decide() returned {new_level!r}")
            self.decisions += 1
            self.switches += int(new_level != self.level)
            self.level = new_level

    def previous_at(self, level: str, before: int) -> Window | None:
        """Most recent window at ``level`` strictly before history index ``before``."""
        for w in reversed(self.history[:before]):
            if w.level == level:
                return w
        return None

    def decide(self, window: Window) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def log_fields(self) -> dict[str, Any]:
        """Extra columns for the episode log (must have the same keys every call)."""
        return {"ctrl_decisions": self.decisions, "ctrl_switches": self.switches, "ctrl_reward": ""}

    def state_dict(self) -> dict[str, Any]:
        return {"level": self.level, "decisions": self.decisions, "switches": self.switches,
                "history": [w.__dict__ for w in self.history]}


def harder(level: str) -> str:
    return LEVELS[min(LEVELS.index(level) + 1, len(LEVELS) - 1)]


def easier(level: str) -> str:
    return LEVELS[max(LEVELS.index(level) - 1, 0)]
