"""Re-evaluate the last checkpoints of training runs on a larger, held-out seed set.

The in-training evaluations use 10 seeds per preset and swing a lot between checkpoints. This
script scores each run's last ``--last-k`` checkpoints greedily on ``--seeds`` seeds per preset,
drawn from a range disjoint from the in-training evaluation seeds, and writes one row per
episode to ``<run_dir>/reeval.csv``.

    python scripts/reevaluate.py results/phase4 --last-k 5 --seeds 100 --workers 8
"""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REEVAL_SEED_OFFSET = 1_000_000  # added to EVAL_SEED_BASE; in-training eval uses offsets 0..eval_seeds-1


def reevaluate_run(run_dir: Path, last_k: int, n_seeds: int, max_pipes: int, force: bool) -> str:
    import torch

    torch.set_num_threads(1)
    from flappy_dda.config import load_config, load_presets, make_env
    from flappy_dda.evaluation.evaluate import EVAL_SEED_BASE, evaluate_greedy
    from flappy_dda.player import DQNAgent

    out = run_dir / "reeval.csv"
    if out.exists() and not force:
        return f"{run_dir.name}: exists, skipped"
    ckpts = sorted((run_dir / "checkpoints").glob("step_*.pt"))[-last_k:]
    if len(ckpts) < last_k:
        return f"{run_dir.name}: only {len(ckpts)} checkpoints, skipped"
    cfg = load_config(run_dir / "config.yaml")
    presets = load_presets((cfg.get("train") or {}).get("presets_file"))
    seeds = [EVAL_SEED_BASE + REEVAL_SEED_OFFSET + i for i in range(n_seeds)]
    rows = []
    for ckpt in ckpts:
        step = int(ckpt.stem.split("_")[1])
        agent = DQNAgent.load(ckpt)
        for e in evaluate_greedy(agent.q_values, lambda: make_env(cfg), presets, seeds, max_pipes):
            rows.append({"step": step, "preset": e.preset, "seed": e.seed, "pipes": e.pipes,
                         "steps": e.steps, "collision": e.collision or ""})
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    return f"{run_dir.name}: {len(ckpts)} checkpoints x {len(rows) // len(ckpts)} episodes"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--last-k", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--max-pipes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--force", action="store_true", help="overwrite existing reeval.csv files")
    args = ap.parse_args()

    run_dirs = sorted({p.parent for root in args.roots for p in root.glob("**/final.pt")})
    if not run_dirs:
        raise SystemExit(f"No finished runs (final.pt) under {args.roots}")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(reevaluate_run, d, args.last_k, args.seeds, args.max_pipes, args.force)
                   for d in run_dirs]
        for fut in futures:
            print(fut.result(), flush=True)


if __name__ == "__main__":
    main()
