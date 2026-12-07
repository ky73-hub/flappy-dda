"""Train a DQN player under one difficulty condition.

    python scripts/train.py --config configs/train_medium.yaml --seed 0
    python scripts/train.py --config configs/train_medium.yaml --name pilot_A \\
        --set rewards.survive=0.0 --set dqn.explore_flap_prob=0.1

Writes results/<name>_s<seed>_<timestamp>/ with config.yaml, meta.json, episodes.csv,
evals.csv, checkpoints/, and final.pt.
"""

from __future__ import annotations

import argparse

from flappy_dda.config import REPO_ROOT, load_config
from flappy_dda.training import train
from flappy_dda.utils import make_run_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "train_medium.yaml"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--name", default=None, help="run name prefix (default: config file stem)")
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="section.key=value")
    ap.add_argument("--out", default=str(REPO_ROOT / "results"))
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    if args.seed is not None:
        cfg["seed"] = args.seed
    name = args.name or args.config.rsplit("/", 1)[-1].removesuffix(".yaml")
    run_dir = make_run_dir(args.out, f"{name}_s{cfg['seed']}", cfg, extra={"overrides": args.overrides})
    print(f"run dir: {run_dir}", flush=True)
    train(cfg, run_dir)


if __name__ == "__main__":
    main()
