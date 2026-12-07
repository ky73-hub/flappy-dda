import csv

import numpy as np
import pytest

from flappy_dda.config import REPO_ROOT, load_config, load_presets, make_env
from flappy_dda.difficulty.fixed import FixedController
from flappy_dda.env import FlappyEnv
from flappy_dda.env.heuristic import lookahead_action
from flappy_dda.evaluation import EvalEpisode, eval_seeds, evaluate_greedy, summarize
from flappy_dda.player import DQNAgent, DQNConfig
from flappy_dda.training import train
from flappy_dda.utils import make_run_dir

TRAIN_CFG = REPO_ROOT / "configs" / "train_medium.yaml"

# ---------------------------------------------------------------- config


def test_train_config_inherits_default_and_applies_overrides():
    cfg = load_config(TRAIN_CFG, ["rewards.survive=0.0", "dqn.explore_flap_prob=0.1", "train.total_steps=5"])
    assert cfg["game"]["gravity"] == 0.25  # inherited from default.yaml
    assert cfg["difficulty"]["name"] == "medium"
    assert cfg["rewards"]["survive"] == 0.0 and cfg["rewards"]["pipe"] == 1.0  # override keeps siblings
    assert cfg["dqn"]["explore_flap_prob"] == 0.1 and cfg["train"]["total_steps"] == 5
    assert "base" not in cfg


def test_bad_override_rejected():
    with pytest.raises(ValueError):
        load_config(REPO_ROOT / "configs" / "default.yaml", ["rewards.survive"])


# ---------------------------------------------------------------- exploration


def test_explore_flap_prob_biases_random_actions():
    agent = DQNAgent(7, 2, DQNConfig(explore_flap_prob=0.1, eps_start=1.0, eps_end=1.0), seed=0)
    flaps = np.mean([agent.act(np.zeros(7, np.float32)) for _ in range(4000)])
    assert flaps == pytest.approx(0.1, abs=0.02)


def test_greedy_ignores_exploration():
    agent = DQNAgent(7, 2, DQNConfig(eps_start=1.0, eps_end=1.0), seed=0)
    obs = np.zeros(7, np.float32)
    expected = int(agent.q_values(obs)[0].argmax())
    assert all(agent.act(obs, greedy=True) == expected for _ in range(50))


# ---------------------------------------------------------------- evaluation


def test_eval_seeds_are_disjoint_from_training_seeds():
    seeds = eval_seeds(50)
    assert len(set(seeds)) == 50
    # Training episodes use seed * 1_000_003 + episode; for seeds <= 100 and < 1M episodes that stays below 1.1e8.
    assert min(seeds) > 100 * 1_000_003 + 1_000_000


def test_evaluate_greedy_matches_sequential_rollouts():
    """Batched lockstep evaluation must give the same episodes as running each one alone."""
    cfg = load_config()
    presets = load_presets()
    agent = DQNAgent(7, 2, DQNConfig(), seed=3)
    seeds = eval_seeds(3)
    batched = evaluate_greedy(agent.q_values, lambda: make_env(cfg), presets, seeds, max_pipes=5)
    assert len(batched) == len(presets) * len(seeds)
    for ep in batched:
        env = make_env(cfg)
        obs, _ = env.reset(seed=ep.seed, options={"difficulty": presets[ep.preset]})
        while True:
            obs, _, term, trunc, info = env.step(agent.act(obs, greedy=True))
            if term or trunc or info["pipes_cleared"] >= 5:
                break
        assert (ep.pipes, ep.steps, ep.collision) == (info["pipes_cleared"], info["steps"], info["collision"])


def test_evaluate_greedy_respects_pipe_cap():
    """Use a Q-function that encodes the lookahead player's choice; it should reach the cap.
    (Runs without action repeat: this tests the evaluator, and the planner reasons per frame.)"""
    cfg = load_config(overrides=["agent.action_repeat=1"])
    presets = {"medium": load_presets()["medium"]}
    envs: list[FlappyEnv] = []

    def make():
        env = make_env(cfg)
        envs.append(env)
        return env

    def q_fn(obs_batch):
        # Rows arrive in the order of still-active envs; match them by observation.
        out = []
        for o in obs_batch:
            env = next(e for e in envs if np.array_equal(e._get_obs(), o) and e._episode_active)
            out.append([0.0, 1.0] if lookahead_action(env) == 1 else [1.0, 0.0])
        return np.array(out)

    eps = evaluate_greedy(q_fn, make, presets, eval_seeds(2), max_pipes=8)
    assert [e.pipes for e in eps] == [8, 8] and all(e.collision is None for e in eps)


def test_summarize():
    eps = [EvalEpisode("easy", 0, 30, 1, None), EvalEpisode("easy", 1, 10, 1, "pipe"),
           EvalEpisode("hard", 0, 0, 1, "floor")]
    s = summarize(eps, success_threshold=20)
    assert s == {"easy_mean_pipes": 20.0, "easy_success": 0.5, "hard_mean_pipes": 0.0, "hard_success": 0.0}


# ---------------------------------------------------------------- training loop


def test_fixed_controller():
    c = FixedController("hard")
    c.observe({"pipes_cleared": 3})
    assert c.select() == "hard"


def test_train_smoke_writes_logs_and_checkpoints(tmp_path):
    cfg = load_config(TRAIN_CFG, [
        "train.total_steps=2000", "train.eval_interval=1000", "train.eval_seeds=2", "train.eval_max_pipes=3",
        "dqn.learning_starts=200", "dqn.buffer_size=1000",
    ])
    run_dir = make_run_dir(tmp_path, "smoke", cfg)
    rows = train(cfg, run_dir, progress=False)
    assert [r["step"] for r in rows] == [0, 1000, 2000]
    assert sorted(p.name for p in (run_dir / "checkpoints").iterdir()) == [
        "step_00000000.pt", "step_00001000.pt", "step_00002000.pt"]
    assert (run_dir / "final.pt").exists()
    episodes = list(csv.DictReader(open(run_dir / "episodes.csv")))
    assert episodes and all(e["difficulty"] == "medium" for e in episodes)
    assert int(episodes[-1]["global_step"]) <= 2000
    evals = list(csv.DictReader(open(run_dir / "evals.csv")))
    assert {"easy_mean_pipes", "medium_success", "hard_mean_pipes"} <= set(evals[0])
    loaded = DQNAgent.load(run_dir / "checkpoints" / "step_00002000.pt")
    # The agent counts decisions: with action_repeat 2 roughly half the 2000-frame budget (a little more,
    # since an episode's final decision can end after one frame).
    assert 1000 <= loaded.env_steps < 1200


def test_train_is_reproducible(tmp_path):
    cfg = load_config(TRAIN_CFG, [
        "train.total_steps=1500", "train.eval_interval=1500", "train.eval_seeds=2", "train.eval_max_pipes=3",
        "dqn.learning_starts=200", "dqn.buffer_size=1000",
    ])
    a = train(cfg, make_run_dir(tmp_path, "a", cfg), progress=False)
    b = train(cfg, make_run_dir(tmp_path, "b", cfg), progress=False)
    strip = lambda rows: [{k: v for k, v in r.items() if not k.endswith("_s")} for r in rows]
    assert strip(a) == strip(b)


def test_unknown_train_key_rejected(tmp_path):
    cfg = load_config(TRAIN_CFG, ["train.totl_steps=5"])
    with pytest.raises(ValueError, match="Unknown train keys"):
        train(cfg, make_run_dir(tmp_path, "x", cfg), progress=False)
