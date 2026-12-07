"""Transparent threshold policy: step difficulty up or down to keep performance in a target band."""

from __future__ import annotations

from flappy_dda.difficulty.base import Window, WindowedController, easier, harder


class RuleBasedController(WindowedController):
    """After each window: mean pipes >= ``high`` -> one level harder; <= ``low`` -> one level easier;
    otherwise stay. Uses the same target band as the Q-learning controller's reward."""

    def __init__(self, low: float, high: float, window: int = 10, start_level: str = "easy"):
        super().__init__(window, start_level)
        if not low < high:
            raise ValueError("need low < high")
        self.low, self.high = low, high

    def decide(self, window: Window) -> str:
        if window.mean_pipes >= self.high:
            return harder(window.level)
        if window.mean_pipes <= self.low:
            return easier(window.level)
        return window.level
