"""Fixed-difficulty controller (the control condition)."""

from __future__ import annotations

from typing import Any


class FixedController:
    """Always picks the same preset. Phase 3 adds the rule-based and Q-learning controllers
    behind the same two methods: ``select()`` before each training episode and ``observe()``
    after it."""

    def __init__(self, preset: str = "medium"):
        self.preset = preset

    def select(self) -> str:
        return self.preset

    def observe(self, episode: dict[str, Any]) -> None:
        pass

    def log_fields(self) -> dict[str, Any]:
        return {"ctrl_decisions": 0, "ctrl_switches": 0, "ctrl_reward": ""}

    def state_dict(self) -> dict[str, Any]:
        return {"level": self.preset}
