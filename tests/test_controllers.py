import csv
import json

import numpy as np
import pytest

from flappy_dda.config import REPO_ROOT, load_config, make_env
from flappy_dda.difficulty import (LEVELS, FixedController, LearningProgressController, QLearningController,
                                   QLearningV2Controller, RandomLevelController, RuleBasedController)
from flappy_dda.difficulty.base import easier, harder
from flappy_dda.env import FLAP, NOOP, FlappyEnv
from flappy_dda.env.wrappers import ActionRepeat
from flappy_dda.training import train
from flappy_dda.utils import make_run_dir


def ep(level, pipes, steps=100):
    return {"difficulty": level, "pipes_cleared": pipes, "steps": steps}


def feed(ctrl, pipes_by_level, n_windows):
    """Drive a controller with a stationary fake player: each level always yields the given pipes."""
    for _ in range(n_windows * ctrl.window):
        lvl = ctrl.select()
        ctrl.observe(ep(lvl, pipes_by_level[lvl]))


# ------------------------------------------------------------------ shared machinery


def test_level_steps_clamp():
    assert harder("easy") == "medium" and harder("hard") == "hard"
    assert easier("hard") == "medium" and easier("easy") == "easy"


def test_windowed_controller_decides_only_at_window_end():
    c = RuleBasedController(low=2, high=5, window=4, start_level="easy")
    for i in range(3):
        c.observe(ep("easy", 10))
        assert c.select() == "easy" and c.decisions == 0
    c.observe(ep("easy", 10))
    assert c.decisions == 1 and c.select() == "medium" and c.switches == 1
    assert c.history[-1].mean_pipes == 10 and c.history[-1].steps == 400


def test_observe_rejects_episode_at_wrong_level():
    c = RuleBasedController(low=2, high=5, window=2)
    with pytest.raises(RuntimeError):
        c.observe(ep("hard", 1))


def test_all_controllers_share_log_columns():
    ctrls = [FixedController(), RuleBasedController(1, 5), QLearningController(1, 5)]
    assert len({tuple(sorted(c.log_fields())) for c in ctrls}) == 1


# ------------------------------------------------------------------ rule-based


def test_rule_based_thresholds():
    c = RuleBasedController(low=2, high=10, window=1, start_level="medium")
    c.observe(ep("medium", 10))  # >= high -> harder
    assert c.select() == "hard"
    c.observe(ep("hard", 5))  # inside band -> stay
    assert c.select() == "hard"
    c.observe(ep("hard", 12))  # already hardest -> stays hard, not a switch
    assert c.select() == "hard" and c.switches == 1
    c.observe(ep("hard", 2))  # <= low -> easier
    assert c.select() == "medium"


def test_rule_based_settles_where_performance_is_in_band():
    c = RuleBasedController(low=3, high=20, window=5, start_level="easy")
    feed(c, {"easy": 40, "medium": 10, "hard": 1}, n_windows=10)
    assert c.select() == "medium"


# ------------------------------------------------------------------ Q-learning


def test_q_state_and_reward_components():
    c = QLearningController(low=5, high=20, window=1, start_level="easy", band_reward=1.0,
                            progress_weight=1.0, switch_penalty=0.5, trend_tolerance=1.0, epsilon=0.0)
    c.observe(ep("easy", 10))  # first window: inside band, no previous -> flat, no switch
    assert c.state_of(0) == (0, 1, 1)
    assert c.reward_of(0) == pytest.approx(1.0)
    c.level = "easy"  # force the next window's level for a deterministic check
    c.observe(ep("easy", 14))  # inside band, +4 vs previous easy window -> up
    assert c.state_of(1) == (0, 1, 2)
    assert c.reward_of(1) == pytest.approx(1.0 + 4 / 20)
    c.level = "hard"
    c.observe(ep("hard", 1))  # below band, first hard window, switched from easy
    assert c.state_of(2) == (2, 0, 1)
    assert c.reward_of(2) == pytest.approx(-0.5)


def test_q_update_rule():
    c = QLearningController(low=5, high=20, window=1, start_level="medium", alpha=0.5, gamma=0.9, epsilon=0.0,
                            band_reward=1.0, progress_weight=0.0, switch_penalty=0.0, seed=1)
    c.observe(ep("medium", 10))  # no update yet (nothing to credit); picks an action
    s0, a0 = c._prev
    assert not c.q.any()
    nxt = LEVELS[a0]
    c.observe(ep(nxt, 10))  # reward 1 (inside band), next state's Q is all zero
    assert c.q[s0 + (a0,)] == pytest.approx(0.5 * (1.0 + 0.9 * 0.0))


def test_q_greedy_tie_break_is_random_but_seeded():
    picks = []
    for seed in range(20):
        c = QLearningController(low=5, high=20, window=1, epsilon=0.0, seed=seed)
        c.observe(ep("easy", 10))
        picks.append(c.select())
    assert len(set(picks)) > 1  # ties are broken randomly
    a = QLearningController(low=5, high=20, window=1, epsilon=0.0, seed=3)
    b = QLearningController(low=5, high=20, window=1, epsilon=0.0, seed=3)
    a.observe(ep("easy", 10))
    b.observe(ep("easy", 10))
    assert a.select() == b.select()


def test_q_controller_does_not_settle_on_easy():
    """Easy is above the band, Medium inside, Hard below: the learned greedy choice should be Medium."""
    c = QLearningController(low=3, high=20, window=2, start_level="easy", epsilon=0.2, seed=0)
    feed(c, {"easy": 40, "medium": 10, "hard": 1}, n_windows=600)
    greedy = {LEVELS[int(np.argmax(c.q[(LEVELS.index(lvl), perf, 1)]))]
              for lvl, perf in [("easy", 2), ("medium", 1), ("hard", 0)]}
    assert greedy == {"medium"}


def test_q_state_dict_is_json_serialisable():
    c = QLearningController(low=3, high=20, window=1)
    feed(c, {"easy": 40, "medium": 10, "hard": 1}, n_windows=5)
    d = json.loads(json.dumps(c.state_dict()))
    assert np.array(d["q"]).shape == (3, 3, 3, 3) and d["decisions"] == 5


# ------------------------------------------------------------------ follow-up controllers


def test_q_v2_graded_reward():
    c = QLearningV2Controller(low=2, high=8, window=1, epsilon=0.0, progress_weight=0.0)
    assert c.band_term(5) == 1.0
    assert c.band_term(1) == pytest.approx(-0.5) and c.band_term(0) == pytest.approx(-1.0)
    assert c.band_term(12) == pytest.approx(-0.5) and c.band_term(100) == pytest.approx(-1.0)


def test_q_v2_learns_to_back_off_and_to_move_up():
    """Easy is too easy, Medium in band, Hard too hard: greedy moves are harder / stay / easier."""
    c = QLearningV2Controller(low=2, high=8, window=2, start_level="easy", epsilon=0.2, seed=0)
    feed(c, {"easy": 40, "medium": 5, "hard": 0}, n_windows=800)
    greedy = {perf: ("easier", "stay", "harder")[int(np.argmax(c.q[perf, 1]))] for perf in range(3)}
    assert greedy == {0: "easier", 1: "stay", 2: "harder"}


def test_q_v2_clamps_moves_at_the_ends():
    c = QLearningV2Controller(low=2, high=8, window=1, start_level="easy", epsilon=1.0, seed=3)
    for _ in range(200):
        lvl = c.select()
        c.observe(ep(lvl, 0))
        assert c.select() in LEVELS


def test_learning_progress_prefers_the_level_that_is_improving():
    c = LearningProgressController(window=1, start_level="easy", epsilon=0.1, seed=0)
    medium_visits = 0
    picks = []
    for _ in range(300):
        lvl = c.select()
        picks.append(lvl)
        if lvl == "medium":
            medium_visits += 1
        pipes = {"easy": 20, "medium": medium_visits, "hard": 0}[lvl]  # only Medium keeps improving
        c.observe(ep(lvl, pipes))
    assert picks[:3] == ["easy", "medium", "hard"]  # unvisited levels are tried first
    assert picks.count("medium") / len(picks) > 0.6


def test_random_level_controller_is_seeded_and_uses_all_levels():
    def run(seed):
        c = RandomLevelController(window=1, seed=seed)
        out = []
        for _ in range(60):
            lvl = c.select()
            out.append(lvl)
            c.observe(ep(lvl, 1))
        return out
    assert run(1) == run(1) and set(run(1)) == set(LEVELS)


def test_target_progress_prefers_the_level_that_improves_the_target():
    from flappy_dda.difficulty import TargetProgressController
    c = TargetProgressController(window=1, epsilon=0.0, alpha=0.5, seed=0)
    score = {"v": 0.0}
    c.set_probe(lambda: score["v"])
    picks = []
    for _ in range(60):
        lvl = c.select()
        picks.append(lvl)
        if lvl == "hard":  # only practising Hard improves the target score
            score["v"] += 1.0
        c.observe(ep(lvl, 1))
    assert set(picks[:10]) >= {"easy", "hard"}  # optimistic values make it try levels early
    assert picks[-20:].count("hard") >= 15


def test_target_progress_requires_a_probe():
    from flappy_dda.difficulty import TargetProgressController
    c = TargetProgressController(window=1)
    with pytest.raises(RuntimeError):
        c.observe(ep("easy", 1))


# ------------------------------------------------------------------ action repeat


def test_action_repeat_flaps_once_then_coasts():
    raw, wrapped = FlappyEnv(), ActionRepeat(FlappyEnv(), 3)
    raw.reset(seed=0)
    wrapped.reset(seed=0)
    for a in (FLAP, NOOP, NOOP):
        raw.step(a)
    _, _, _, _, info = wrapped.step(FLAP)
    assert info["steps"] == 3 and wrapped.bird_y == raw.bird_y and wrapped.bird_vel == raw.bird_vel


def test_action_repeat_sums_rewards_and_stops_at_termination():
    env = ActionRepeat(FlappyEnv(), 4)
    env.reset(seed=0)
    total, term = 0.0, False
    while not term:
        _, r, term, _, info = env.step(NOOP)
        total += r
    assert info["collision"] == "floor"
    raw = FlappyEnv()
    raw.reset(seed=0)
    raw_total, t = 0.0, False
    while not t:
        _, r, t, _, raw_info = raw.step(NOOP)
        raw_total += r
    assert total == pytest.approx(raw_total) and info["steps"] == raw_info["steps"]


def test_make_env_applies_action_repeat_and_forwards_attributes():
    env = make_env(load_config(overrides=["agent.action_repeat=2"]))
    env.reset(seed=0)
    assert isinstance(env, ActionRepeat) and env.difficulty.name == "medium"
    with pytest.raises(ValueError):
        make_env(load_config(overrides=["agent.repeat=2"]))


# ------------------------------------------------------------------ training integration

SMOKE = ["train.total_steps=3000", "train.eval_interval=1500", "train.eval_seeds=2", "train.eval_max_pipes=3",
         "dqn.learning_starts=200", "dqn.buffer_size=1000"]


@pytest.mark.parametrize("controller", ["rule", "qlearn", "qlearn_v2", "lp", "random", "target"])
def test_training_with_adaptive_controller(tmp_path, controller):
    cfg = load_config(REPO_ROOT / "configs" / "train_medium.yaml", SMOKE + [
        f"train.controller={controller}", "train.controller_params={low: 0.5, high: 2, window: 3}"])
    run_dir = make_run_dir(tmp_path, controller, cfg)
    train(cfg, run_dir, progress=False)
    rows = list(csv.DictReader(open(run_dir / "episodes.csv")))
    levels = [r["difficulty"] for r in rows]
    # Difficulty can only change at window boundaries (every 3 episodes).
    for i in range(1, len(levels)):
        if levels[i] != levels[i - 1]:
            assert i % 3 == 0
    assert int(rows[-1]["ctrl_decisions"]) == len(rows) // 3
    states = [json.loads(line) for line in open(run_dir / "controller.jsonl")]
    assert [s["step"] for s in states] == [0, 1500, 3000]


def test_training_budget_counts_frames_with_action_repeat(tmp_path):
    cfg = load_config(REPO_ROOT / "configs" / "train_medium.yaml", SMOKE + ["agent.action_repeat=2"])
    run_dir = make_run_dir(tmp_path, "rep", cfg)
    rows = train(cfg, run_dir, progress=False)
    assert [r["step"] for r in rows] == [0, 1500, 3000]
    eps = list(csv.DictReader(open(run_dir / "episodes.csv")))
    frames = sum(int(e["steps"]) for e in eps)
    assert int(eps[-1]["global_step"]) == frames <= 3000
