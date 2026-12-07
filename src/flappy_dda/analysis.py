"""Post-hoc analysis of difficulty-controller decisions from a run's episodes.csv."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from flappy_dda.difficulty import LEVELS

PERF = ("below", "inside", "above")


@dataclass
class Window:
    idx: int
    level: str
    pipes: list[int]
    mean: float
    start: int  # first frame of the window
    end: int  # last frame of the window
    perf: str  # below / inside / above the band
    trend: str  # down / flat / up versus the previous window at the same level
    next_level: str | None  # level the controller chose for the next window
    reward: float | None  # controller reward logged for this window, if any


def load_windows(run_dir: str | Path, window: int, low: float, high: float, tol: float = 1.0) -> list[Window]:
    """Rebuild the controller's decision windows from episodes.csv.

    Uses the Q-learning controller's conventions: performance buckets below (< low), inside
    ([low, high]) and above (> high); trend versus the previous window at the same level with
    ``tol`` tolerance.
    """
    eps = pd.read_csv(Path(run_dir) / "episodes.csv")
    out: list[Window] = []
    last_mean: dict[str, float] = {}
    for i in range(len(eps) // window):
        g = eps.iloc[i * window:(i + 1) * window]
        lvl, mean = g.difficulty.iloc[0], float(g.pipes_cleared.mean())
        perf = "below" if mean < low else "above" if mean > high else "inside"
        prev = last_mean.get(lvl)
        trend = "flat" if prev is None or abs(mean - prev) <= tol else ("up" if mean > prev else "down")
        last_mean[lvl] = mean
        nxt = eps.difficulty.iloc[(i + 1) * window] if (i + 1) * window < len(eps) else None
        r = g.ctrl_reward.iloc[-1] if "ctrl_reward" in g else float("nan")
        out.append(Window(i, lvl, g.pipes_cleared.astype(int).tolist(), mean,
                          int(g.global_step.iloc[0] - g.steps.iloc[0]), int(g.global_step.iloc[-1]), perf, trend,
                          nxt, None if pd.isna(r) or r == "" else float(r)))
    return out


def move_of(level: str, next_level: str) -> str:
    a, b = LEVELS.index(level), LEVELS.index(next_level)
    return "harder" if b > a else "easier" if b < a else "stay"


def decision_table(windows: list[Window]) -> pd.DataFrame:
    """One row per decision: the window's level and performance bucket, and the move that followed."""
    return pd.DataFrame([{"level": w.level, "perf": w.perf, "move": move_of(w.level, w.next_level)}
                         for w in windows if w.next_level is not None])
