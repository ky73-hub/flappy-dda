"""Run a fixed (non-learning) policy for N episodes and log one row per episode.

Examples:
    python scripts/run_episodes.py --policy random --episodes 100
    python scripts/run_episodes.py --policy lookahead --episodes 20 --max-pipes 100
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from flappy_dda.config import DEFAULT_CONFIG, REPO_ROOT, load_config, make_env
from flappy_dda.env.heuristic import lookahead_action, random_action
from flappy_dda.utils import EpisodeLogger, make_run_dir, seed_everything


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--policy", choices=["random", "noop", "lookahead"], default="random")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=None, help="overrides the config seed")
    ap.add_argument("--max-pipes", type=int, default=None, help="stop an episode after this many pipes")
    ap.add_argument("--out", default=str(REPO_ROOT / "results"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 0) if args.seed is None else args.seed
    cfg["seed"] = seed
    seed_everything(seed)
    env = make_env(cfg)
    rng = np.random.default_rng(seed)

    policies = {
        "random": lambda: random_action(rng),
        "noop": lambda: 0,
        "lookahead": lambda: lookahead_action(env),
    }
    policy = policies[args.policy]

    run_dir = make_run_dir(args.out, f"{args.policy}_s{seed}", cfg, extra={"policy": args.policy, "args": vars(args)})
    total_steps = 0
    t0 = time.time()
    pipes = []
    with EpisodeLogger(run_dir / "episodes.csv") as log:
        for ep in range(args.episodes):
            # Episode i uses seed (seed * 1_000_003 + i), so episodes are individually replayable.
            obs, info = env.reset(seed=seed * 1_000_003 + ep)
            ep_return, done, capped = 0.0, False, False
            while not done:
                obs, reward, terminated, truncated, info = env.step(policy())
                ep_return += reward
                total_steps += 1
                capped = args.max_pipes is not None and info["pipes_cleared"] >= args.max_pipes
                done = terminated or truncated or capped
            pipes.append(info["pipes_cleared"])
            d = env.difficulty
            log.log(
                {
                    "episode": ep,
                    "global_step": total_steps,
                    "difficulty": d.name,
                    "pipe_gap": d.pipe_gap,
                    "pipe_spacing": d.pipe_spacing,
                    "pipes_cleared": info["pipes_cleared"],
                    "steps": info["steps"],
                    "return": round(ep_return, 4),
                    "collision": info["collision"] or "",
                    "terminated": terminated,
                    "truncated": truncated or (capped and not terminated),
                }
            )

    dt = time.time() - t0
    print(f"{args.policy}: {args.episodes} episodes, {total_steps} steps in {dt:.1f}s")
    print(f"pipes cleared: mean {np.mean(pipes):.2f}, max {max(pipes)}")
    print(f"log: {run_dir / 'episodes.csv'}")


if __name__ == "__main__":
    main()
