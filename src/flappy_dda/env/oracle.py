"""Exhaustive feasibility check: how many pipes can *any* action sequence clear?

The game is deterministic once the gap centres are known, so we can track the full set
of reachable bird states (y, velocity) frame by frame. Each frame, every state branches
into "flap" and "no flap"; states that collide are dropped, and near-duplicates are
merged (y rounded to ``y_resolution`` px; velocity takes exact values on a 0.25 grid).

If the reachable set becomes empty at frame t, no player can survive past t on this seed,
so the number of pipes cleared by then is an upper bound for every policy. Merging
nearby states makes this a close approximation rather than an exact bound; with
``y_resolution`` of 1 px the error is well under the 48 px bird height.

Used in Phase 1 to make sure every difficulty preset is actually winnable, so scores
measure the player rather than impossible pipe sequences.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from flappy_dda.env.flappy_env import DifficultyParams, FlappyEnv


@dataclass
class FeasibilityResult:
    max_pipes: int  # pipes clearable by the best possible action sequence (capped at target)
    reached_target: bool
    frames: int  # frames survived by the best sequence
    mean_states: float  # average size of the reachable set (a rough "room for error" measure)


def gap_centers(env: FlappyEnv, seed: int, difficulty: DifficultyParams, n: int) -> list[float]:
    """The first ``n`` gap centres the env will generate for this seed (without disturbing ``env``)."""
    env = copy.deepcopy(env)
    env.reset(seed=seed, options={"difficulty": difficulty})
    centers = [p.gap_center for p in env.pipes]
    g = env.game
    while len(centers) < n:  # the env draws exactly one uniform per pipe, in order
        centers.append(float(env.np_random.uniform(g.gap_center_min, g.gap_center_max)))
    return centers[:n]


def max_pipes_feasible(
    env: FlappyEnv,
    seed: int,
    difficulty: DifficultyParams,
    target_pipes: int = 100,
    y_resolution: float = 1.0,
) -> FeasibilityResult:
    g = env.game
    d = difficulty
    centers = np.array(gap_centers(env, seed, d, target_pipes + 2))
    pipe_x0 = g.first_pipe_x + d.pipe_spacing * np.arange(len(centers))
    gap_top = centers - d.pipe_gap / 2
    gap_bot = centers + d.pipe_gap / 2

    half_w, half_h, half_pw = g.bird_width / 2, g.bird_height / 2, g.pipe_width / 2
    bird_left, bird_right = g.bird_x - half_w, g.bird_x + half_w
    # Frame at which pipe i counts as cleared (its right edge strictly behind the bird's left edge).
    clear_frame = np.floor((pipe_x0 + half_pw - bird_left) / g.pipe_speed).astype(int) + 1
    last_frame = int(clear_frame[target_pipes - 1])

    y = np.array([g.bird_start_y])
    v = np.array([0.0])
    sizes = []
    frames_survived = 0
    for t in range(1, last_frame + 1):
        v_new = np.concatenate([v + g.gravity, np.full(len(v), g.flap_velocity + g.gravity)])
        y_new = np.concatenate([y, y]) + v_new

        top, bottom = y_new - half_h, y_new + half_h
        alive = (bottom < g.floor_y) & (top > g.ceiling_y)
        px = pipe_x0 - g.pipe_speed * t
        overlapping = np.nonzero((bird_right > px - half_pw) & (bird_left < px + half_pw))[0]
        for i in overlapping:
            alive &= (top >= gap_top[i]) & (bottom <= gap_bot[i])
        y_new, v_new = y_new[alive], v_new[alive]
        if len(y_new) == 0:
            break

        # Merge near-duplicate states.
        key = np.round(y_new / y_resolution).astype(np.int64) * 10_000 + np.round(v_new * 4).astype(np.int64)
        _, idx = np.unique(key, return_index=True)
        y, v = y_new[idx], v_new[idx]
        sizes.append(len(y))
        frames_survived = t

    cleared = int(np.sum(clear_frame <= frames_survived))
    cleared = min(cleared, target_pipes)
    return FeasibilityResult(
        max_pipes=cleared,
        reached_target=cleared >= target_pipes,
        frames=frames_survived,
        mean_states=float(np.mean(sizes)) if sizes else 0.0,
    )
