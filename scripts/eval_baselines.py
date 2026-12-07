"""Random-action baselines on the common evaluation settings (same presets, seeds, and cap as training evals).

    python scripts/eval_baselines.py --seeds 100
"""

from __future__ import annotations

import argparse

import numpy as np

from flappy_dda.config import load_config, load_presets, make_env
from flappy_dda.evaluation import eval_seeds, evaluate_greedy, summarize


def random_q_fn(flap_prob: float, rng: np.random.Generator):
    """Q-values whose argmax is 'flap' with probability ``flap_prob``, independently per row."""

    def q(obs_batch: np.ndarray) -> np.ndarray:
        flap = rng.random(len(obs_batch)) < flap_prob
        return np.column_stack([~flap, flap]).astype(np.float32)

    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--max-pipes", type=int, default=100)
    ap.add_argument("--success-threshold", type=int, default=20)
    ap.add_argument("--flap-probs", type=float, nargs="+", default=[0.5, 0.1, 0.03, 0.01])
    args = ap.parse_args()

    cfg = load_config()
    presets = load_presets()
    for p in args.flap_probs:
        eps = evaluate_greedy(random_q_fn(p, np.random.default_rng(0)), lambda: make_env(cfg), presets,
                              eval_seeds(args.seeds), args.max_pipes)
        s = summarize(eps, args.success_threshold)
        print(f"random flap p={p:<5} " + "  ".join(f"{k}={v:.3f}" for k, v in s.items()))


if __name__ == "__main__":
    main()
