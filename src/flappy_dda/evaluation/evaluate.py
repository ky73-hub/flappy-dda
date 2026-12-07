"""Greedy evaluation on fixed difficulty settings with preselected seeds.

All evaluation episodes for one call run in lockstep, and their observations go through
the Q-network as a single batch each frame, which is much faster than one episode at a time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from flappy_dda.env.flappy_env import DifficultyParams, FlappyEnv

# Evaluation seeds live far away from training-episode seeds (seed * 1_000_003 + episode).
EVAL_SEED_BASE = 900_000_000


def eval_seeds(n: int) -> list[int]:
    return [EVAL_SEED_BASE + i for i in range(n)]


@dataclass
class EvalEpisode:
    preset: str
    seed: int
    pipes: int
    steps: int
    collision: str | None  # None if the episode hit the pipe cap


def evaluate_greedy(
    q_fn: Callable[[np.ndarray], np.ndarray],
    make_env: Callable[[], FlappyEnv],
    presets: dict[str, DifficultyParams],
    seeds: list[int],
    max_pipes: int,
) -> list[EvalEpisode]:
    """Run one greedy episode per (preset, seed); stop each at a collision or ``max_pipes``.

    ``q_fn`` maps a (batch, obs_dim) array to (batch, n_actions) Q-values.
    """
    jobs = [(name, d, s) for name, d in presets.items() for s in seeds]
    envs = [make_env() for _ in jobs]
    obs = np.stack([env.reset(seed=s, options={"difficulty": d})[0] for env, (_, d, s) in zip(envs, jobs)])
    results: list[EvalEpisode | None] = [None] * len(jobs)
    active = list(range(len(jobs)))
    while active:
        actions = q_fn(obs[active]).argmax(axis=1)
        still = []
        for i, a in zip(active, actions):
            o, _, term, trunc, info = envs[i].step(int(a))
            obs[i] = o
            if term or trunc or info["pipes_cleared"] >= max_pipes:
                name, _, s = jobs[i]
                results[i] = EvalEpisode(name, s, info["pipes_cleared"], info["steps"], info["collision"])
            else:
                still.append(i)
        active = still
    return results  # type: ignore[return-value]


def summarize(episodes: list[EvalEpisode], success_threshold: int) -> dict[str, float]:
    """Per-preset mean pipes and fraction of episodes reaching ``success_threshold`` pipes."""
    out: dict[str, float] = {}
    for preset in dict.fromkeys(e.preset for e in episodes):
        pipes = np.array([e.pipes for e in episodes if e.preset == preset])
        out[f"{preset}_mean_pipes"] = float(pipes.mean())
        out[f"{preset}_success"] = float((pipes >= success_threshold).mean())
    return out
