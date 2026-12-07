"""Training loop: one DQN player, one difficulty controller, a fixed environment-step budget.

Every ``eval_interval`` steps the greedy player is evaluated on all presets with fixed seeds
and a checkpoint is saved, so every condition is judged on the same common settings.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from flappy_dda.config import load_presets, make_env
from flappy_dda.difficulty import (FixedController, LearningProgressController, QLearningController,
                                   QLearningV2Controller, RandomLevelController, RuleBasedController,
                                   TargetProgressController)
from flappy_dda.evaluation import EVAL_SEED_BASE, eval_seeds, evaluate_greedy, summarize
from flappy_dda.player import DQNAgent, DQNConfig
from flappy_dda.utils import EpisodeLogger, seed_everything

PROBE_SEED_OFFSET = 2_000_000  # re-evaluation uses EVAL_SEED_BASE + 1_000_000 + i

TRAIN_DEFAULTS: dict[str, Any] = {
    "total_steps": 500_000,
    "controller": "fixed",  # fixed | rule | qlearn | qlearn_v2 | lp | random | target
    "fixed_preset": "medium",
    "controller_params": {},  # kwargs for RuleBasedController / QLearningController
    "max_episode_pipes": 200,  # training episodes are truncated here (bootstrapping continues)
    "eval_interval": 25_000,
    "eval_seeds": 10,
    "eval_max_pipes": 100,
    "success_threshold": 20,
    "torch_threads": 1,
    "presets_file": None,  # level definitions (easy/medium/hard keys); None = configs/presets.yaml
}


def make_controller(train_cfg: dict[str, Any], seed: int):
    kind, params = train_cfg["controller"], dict(train_cfg["controller_params"] or {})
    if kind == "fixed":
        return FixedController(train_cfg["fixed_preset"])
    if kind == "rule":
        return RuleBasedController(**params)
    if kind == "qlearn":
        return QLearningController(**{"seed": seed, **params})
    if kind == "qlearn_v2":
        return QLearningV2Controller(**{"seed": seed, **params})
    if kind == "lp":
        return LearningProgressController(**{"seed": seed, **params})
    if kind == "random":
        return RandomLevelController(**{"seed": seed, **params})
    if kind == "target":
        return TargetProgressController(**{"seed": seed, **params})
    raise ValueError(f"Unknown controller {kind!r}")


def train(cfg: dict[str, Any], run_dir: Path, progress: bool = True) -> list[dict[str, Any]]:
    tc = {**TRAIN_DEFAULTS, **cfg.get("train", {})}
    unknown = set(cfg.get("train", {})) - set(TRAIN_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown train keys: {sorted(unknown)}")
    seed = int(cfg.get("seed", 0))
    seed_everything(seed)
    torch.set_num_threads(tc["torch_threads"])

    presets = load_presets(tc["presets_file"])
    env = make_env(cfg)
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, DQNConfig.from_dict(cfg.get("dqn")), seed=seed)
    controller = make_controller(tc, seed)
    seeds_eval = eval_seeds(tc["eval_seeds"])
    if hasattr(controller, "set_probe"):
        # Probe episodes: greedy, on the controller's target level, with seeds disjoint from training,
        # in-training evaluation and re-evaluation seeds. They are not trained on and not counted in the budget.
        probe_seeds = [EVAL_SEED_BASE + PROBE_SEED_OFFSET + i for i in range(controller.probe_seeds)]
        target = {controller.target: presets[controller.target]}

        def probe() -> float:
            eps = evaluate_greedy(agent.q_values, lambda: make_env(cfg), target, probe_seeds,
                                  controller.probe_max_pipes)
            return float(np.mean([e.pipes for e in eps]))

        controller.set_probe(probe)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    eval_rows: list[dict[str, Any]] = []
    eval_file = open(run_dir / "evals.csv", "w", newline="")
    eval_writer: csv.DictWriter | None = None

    def run_eval(step: int, elapsed: float):
        nonlocal eval_writer
        t = time.time()
        eps = evaluate_greedy(agent.q_values, lambda: make_env(cfg), presets, seeds_eval, tc["eval_max_pipes"])
        row = {"step": step, "episodes": episode, "epsilon": round(agent.epsilon, 4),
               **{k: round(v, 4) for k, v in summarize(eps, tc["success_threshold"]).items()},
               "train_elapsed_s": round(elapsed, 1), "eval_s": round(time.time() - t, 1)}
        if eval_writer is None:
            eval_writer = csv.DictWriter(eval_file, fieldnames=list(row))
            eval_writer.writeheader()
        eval_writer.writerow(row)
        eval_file.flush()
        eval_rows.append(row)
        agent.save(ckpt_dir / f"step_{step:08d}.pt")
        with open(run_dir / "controller.jsonl", "a") as f:
            f.write(json.dumps({"step": step, **controller.state_dict()}) + "\n")
        if progress:
            means = "  ".join(f"{p}={row[f'{p}_mean_pipes']:.1f}" for p in presets)
            print(f"[step {step:>8}] eps={agent.epsilon:.3f} ep={episode} eval pipes: {means}", flush=True)

    episode = 0
    log = EpisodeLogger(run_dir / "episodes.csv")
    t0 = time.time()
    run_eval(0, 0.0)

    def start_episode():
        name = controller.select()
        o, _ = env.reset(seed=seed * 1_000_003 + episode, options={"difficulty": presets[name]})
        return o, name

    # The budget, evaluation points, and logs count game frames ("environment steps"), so runs
    # with different action repeats are compared at equal interaction. With action_repeat = 1 a
    # frame and an agent decision are the same thing.
    obs, preset = start_episode()
    ep_return, ep_losses = 0.0, []
    frames, ep_frames = 0, 0
    next_eval = tc["eval_interval"]
    while frames < tc["total_steps"]:
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        frames += info["steps"] - ep_frames
        ep_frames = info["steps"]
        truncated = truncated or info["pipes_cleared"] >= tc["max_episode_pipes"]
        loss = agent.observe(obs, action, reward, next_obs, terminated)
        if loss is not None:
            ep_losses.append(loss)
        ep_return += reward
        obs = next_obs

        if terminated or truncated:
            record = {
                "episode": episode, "global_step": frames, "difficulty": preset,
                "pipes_cleared": info["pipes_cleared"], "steps": info["steps"],
                "return": round(ep_return, 4), "collision": info["collision"] or "",
                "truncated": bool(truncated and not terminated), "epsilon": round(agent.epsilon, 4),
                "mean_loss": round(float(np.mean(ep_losses)), 6) if ep_losses else "",
            }
            controller.observe(record)
            record.update(controller.log_fields())
            log.log(record)
            episode += 1
            obs, preset = start_episode()
            ep_return, ep_losses, ep_frames = 0.0, [], 0

        if frames >= next_eval:
            run_eval(next_eval, time.time() - t0)
            next_eval += tc["eval_interval"]

    log.close()
    eval_file.close()
    agent.save(run_dir / "final.pt")
    return eval_rows
