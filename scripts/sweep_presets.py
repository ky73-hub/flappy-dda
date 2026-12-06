"""Phase 1: map playability and difficulty over a (pipe_gap, pipe_spacing) grid.

For each grid cell and seed it records:
  * lookahead   - pipes cleared by the scripted lookahead player (no noise)
  * noisy_<p>   - same player, but each frame its action is flipped with probability p
                  (models an imperfect player; shows how forgiving a setting is)
  * feasible    - max pipes clearable by any action sequence (exhaustive oracle); only
                  computed when the clean lookahead player fails, since success already
                  proves feasibility

Writes a long-format CSV and prints pivot tables.

    python scripts/sweep_presets.py --seeds 10 --pipes 50
"""

from __future__ import annotations

import argparse
import itertools
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from flappy_dda.config import REPO_ROOT, load_config, make_env
from flappy_dda.env.flappy_env import DifficultyParams
from flappy_dda.env.heuristic import lookahead_action
from flappy_dda.env.oracle import max_pipes_feasible

CFG = load_config()


def play(env, seed, diff, target, noise, rng):
    env.reset(seed=seed, options={"difficulty": diff})
    while True:
        a = lookahead_action(env)
        if noise and rng.random() < noise:
            a = 1 - a
        _, _, term, trunc, info = env.step(a)
        if term or trunc or info["pipes_cleared"] >= target:
            return info["pipes_cleared"], info["collision"]


def run_cell(job):
    gap, spacing, seed, target, noises = job
    env = make_env(CFG)
    diff = DifficultyParams(gap, spacing, name=f"{gap}/{spacing}")
    row = {"gap": gap, "spacing": spacing, "seed": seed}
    pipes, _ = play(env, seed, diff, target, 0.0, None)
    row["lookahead"] = pipes
    for p in noises:
        rng = np.random.default_rng([seed, int(p * 1e6)])
        row[f"noisy_{p}"] = play(env, seed, diff, target, p, rng)[0]
    if pipes >= target:
        row["feasible"] = target
    else:
        row["feasible"] = max_pipes_feasible(env, seed, diff, target_pipes=target, y_resolution=2.0).max_pipes
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaps", type=float, nargs="+", default=[240, 260, 280, 300, 320, 340, 360, 400])
    ap.add_argument("--spacings", type=float, nargs="+", default=[400, 450, 500, 550, 600, 650, 720, 800])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--pipes", type=int, default=50)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.005, 0.02])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "phase1_sweep.csv"))
    args = ap.parse_args()

    jobs = [
        (g, s, seed, args.pipes, args.noise)
        for g, s, seed in itertools.product(args.gaps, args.spacings, range(args.seeds))
    ]
    t0 = time.time()
    with Pool(args.workers) as pool:
        rows = pool.map(run_cell, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(jobs)} jobs in {time.time() - t0:.0f}s -> {args.out}\n")

    pd.set_option("display.width", 200)
    for col in ["feasible", "lookahead", *[f"noisy_{p}" for p in args.noise]]:
        print(f"== mean {col} (cap {args.pipes}); rows = gap, cols = spacing")
        print(df.pivot_table(index="gap", columns="spacing", values=col, aggfunc="mean").round(1), "\n")
    print("== fraction of seeds where the oracle finds all pipes clearable")
    print(df.assign(ok=df.feasible >= args.pipes).pivot_table(index="gap", columns="spacing", values="ok").round(2))


if __name__ == "__main__":
    main()
