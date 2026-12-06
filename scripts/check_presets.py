"""Phase 1 evidence: check that difficulty presets are winnable and well separated.

For each preset, the exhaustive oracle (flappy_dda.env.oracle) computes, per seed, how many
pipes the best possible action sequence clears (capped at --pipes) and the mean size of the
reachable state set (a "room for error" measure: larger means more forgiving).

    python scripts/check_presets.py                          # presets from configs/presets.yaml
    python scripts/check_presets.py --candidate hard=260/550 --candidate hard2=280/550
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

import pandas as pd

from flappy_dda.config import load_config, load_presets, make_env
from flappy_dda.env.flappy_env import DifficultyParams
from flappy_dda.env.oracle import max_pipes_feasible

CFG = load_config()


def job(args):
    diff, seed, pipes, y_res = args
    r = max_pipes_feasible(make_env(CFG), seed, diff, target_pipes=pipes, y_resolution=y_res)
    return {"preset": diff.name, "gap": diff.pipe_gap, "spacing": diff.pipe_spacing, "seed": seed,
            "max_pipes": r.max_pipes, "reached": r.reached_target, "mean_states": r.mean_states}


def parse_candidate(s: str) -> DifficultyParams:
    name, vals = s.split("=")
    gap, spacing = vals.split("/")
    return DifficultyParams(float(gap), float(spacing), name=name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", action="append", default=[], help="name=gap/spacing (repeatable)")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--pipes", type=int, default=100)
    ap.add_argument("--y-resolution", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="optional CSV path for per-seed results")
    args = ap.parse_args()

    presets = [parse_candidate(c) for c in args.candidate] or list(load_presets().values())
    seeds = range(args.seed_offset, args.seed_offset + args.seeds)
    jobs = [(d, s, args.pipes, args.y_resolution) for d in presets for s in seeds]
    t0 = time.time()
    with Pool(args.workers) as pool:
        df = pd.DataFrame(pool.map(job, jobs, chunksize=1))
    if args.out:
        df.to_csv(args.out, index=False)

    summary = df.groupby(["preset", "gap", "spacing"], sort=False).agg(
        winnable=("reached", "mean"),
        worst_max_pipes=("max_pipes", "min"),
        mean_states=("mean_states", "mean"),
        states_sd=("mean_states", "std"),
    )
    pd.set_option("display.width", 200)
    print(f"{len(jobs)} oracle runs ({args.pipes} pipes, {args.seeds} seeds) in {time.time() - t0:.0f}s")
    print(summary.round(2))
    print("\nwinnable = fraction of seeds where all pipes are clearable; "
          "mean_states = reachable-set size (room for error)")
    return summary


if __name__ == "__main__":
    main()
