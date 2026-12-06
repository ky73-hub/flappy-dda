import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from flappy_dda.config import load_config, load_presets, make_env
from flappy_dda.env import FLAP, NOOP, DifficultyParams, FlappyEnv, GameConfig, RewardConfig
from flappy_dda.env.heuristic import lookahead_action

EASYISH = DifficultyParams(pipe_gap=360, pipe_spacing=800, name="easyish")
HARDISH = DifficultyParams(pipe_gap=260, pipe_spacing=450, name="hardish")


def run(env, policy, seed, max_pipes=None, max_steps=100_000):
    obs, info = env.reset(seed=seed)
    traj = [obs]
    for _ in range(max_steps):
        obs, r, term, trunc, info = env.step(policy())
        traj.append(obs)
        if term or trunc or (max_pipes is not None and info["pipes_cleared"] >= max_pipes):
            break
    return np.array(traj), info


def test_gymnasium_api():
    check_env(FlappyEnv(), skip_render_check=True)


def test_default_config_matches_dataclass_defaults():
    env = make_env(load_config())
    assert env.game == GameConfig()
    assert env.rewards == RewardConfig()
    assert (env.difficulty.pipe_gap, env.difficulty.pipe_spacing) == (300, 720)


def test_noop_hits_floor_with_boundary_penalty():
    env = FlappyEnv()
    env.reset(seed=0)
    while True:
        _, r, term, trunc, info = env.step(NOOP)
        if term:
            break
    assert info["collision"] == "floor"
    assert r == env.rewards.boundary_collision
    assert info["pipes_cleared"] == 0


def test_always_flap_hits_ceiling():
    env = FlappyEnv()
    env.reset(seed=0)
    while True:
        _, r, term, _, info = env.step(FLAP)
        if term:
            break
    assert info["collision"] == "ceiling"


def test_pipe_collision_and_penalty():
    env = FlappyEnv()
    env.reset(seed=0)
    p = env.pipes[0]
    # Place the pipe right in front of the bird with the gap far above it.
    p.x = env.game.bird_x + env.game.pipe_width / 2 + env.game.bird_width / 2 + 1
    p.gap_center = env.game.gap_center_min
    env.bird_y = env.game.gap_center_max + 100
    env.bird_vel = env.game.flap_velocity  # rising, so it does not hit the floor first
    _, r, term, _, info = env.step(NOOP)
    assert term and info["collision"] == "pipe"
    assert r == env.rewards.pipe_collision


def test_step_after_termination_raises():
    env = FlappyEnv()
    env.reset(seed=0)
    term = False
    while not term:
        _, _, term, _, _ = env.step(NOOP)
    with pytest.raises(RuntimeError):
        env.step(NOOP)


def test_same_seed_is_deterministic():
    env = FlappyEnv()
    a, ia = run(env, lambda: lookahead_action(env), seed=3, max_pipes=5)
    b, ib = run(env, lambda: lookahead_action(env), seed=3, max_pipes=5)
    assert np.array_equal(a, b) and ia == ib


def test_different_seeds_give_different_pipes():
    env = FlappyEnv()
    env.reset(seed=1)
    c1 = [p.gap_center for p in env.pipes]
    env.reset(seed=2)
    c2 = [p.gap_center for p in env.pipes]
    assert c1 != c2


def test_lookahead_player_clears_pipes_and_count_is_exact():
    """The game is winnable, and pipes_cleared counts exactly the pipes the bird got past."""
    env = FlappyEnv()
    for seed in range(3):
        env.reset(seed=seed)
        cleared = []  # keep references so pipe objects are not freed and compared by identity
        rewards_for_pipes = 0
        while env.pipes_cleared < 20:
            _, r, term, _, info = env.step(lookahead_action(env))
            assert not term, f"lookahead player died on seed {seed} at {info}"
            if r == env.rewards.pipe:
                rewards_for_pipes += 1
            for p in env.pipes:
                if p.cleared and not any(q is p for q in cleared):
                    cleared.append(p)
        assert info["pipes_cleared"] == 20 == len(cleared) == rewards_for_pipes


@pytest.mark.parametrize("diff", [EASYISH, HARDISH])
def test_difficulty_sets_gap_and_spacing_only(diff):
    base = FlappyEnv()
    env = FlappyEnv()
    base.reset(seed=7)
    env.reset(seed=7, options={"difficulty": diff})
    assert env.difficulty == diff and env.game == base.game and env.rewards == base.rewards
    for _ in range(400):  # long enough to generate several pipes
        if env.step(lookahead_action(env))[2]:
            break
    xs = [p.x for p in env.pipes]
    assert all(p.gap == diff.pipe_gap for p in env.pipes)
    assert np.allclose(np.diff(xs), diff.pipe_spacing)


def test_gap_center_sequence_is_shared_across_difficulties():
    """Same seed -> same gap centres regardless of difficulty, so eval settings are comparable."""
    centers = []
    for diff in (EASYISH, HARDISH):
        env = FlappyEnv(difficulty=diff)
        env.reset(seed=11)
        # Drive the pipe generator directly (independent of whether a player survives).
        while len(env.pipes) < 8:
            for p in env.pipes:
                p.cleared = True
            env._ensure_pipes()
        centers.append([p.gap_center for p in env.pipes[:8]])
    assert centers[0] == centers[1]


def test_difficulty_persists_until_next_reset_option():
    env = FlappyEnv()
    env.reset(seed=0, options={"difficulty": HARDISH})
    env.reset(seed=1)
    assert env.difficulty == HARDISH
    env.reset(seed=2, options={"difficulty": {"pipe_gap": 330, "pipe_spacing": 600}})
    assert env.difficulty.pipe_gap == 330


def test_difficulty_has_no_mid_episode_setter():
    env = FlappyEnv()
    env.reset(seed=0)
    with pytest.raises(AttributeError):
        env.difficulty = HARDISH


def test_invalid_difficulty_rejected():
    with pytest.raises(ValueError):
        FlappyEnv(difficulty=DifficultyParams(pipe_gap=700, pipe_spacing=600))  # gap does not fit
    with pytest.raises(ValueError):
        FlappyEnv(difficulty=DifficultyParams(pipe_gap=300, pipe_spacing=50))  # pipes overlap


def test_truncation_at_max_steps():
    env = FlappyEnv(game=GameConfig(max_steps=50))
    env.reset(seed=0)
    for i in range(50):
        _, _, term, trunc, _ = env.step(lookahead_action(env))
        assert not term
    assert trunc


def test_observation_is_normalised():
    env = FlappyEnv()
    traj, _ = run(env, lambda: lookahead_action(env), seed=0, max_pipes=10)
    assert traj.dtype == np.float32 and traj.shape[1] == FlappyEnv.OBS_DIM == 7
    assert np.all(np.abs(traj) < 3.0)  # dx to the pipe after next can reach ~2.5 screen widths
    assert np.all((traj[:, 0] > 0) & (traj[:, 0] < 1))  # bird stays inside playfield while alive
    assert np.all(traj[:, 2] > -0.5)  # next pipe is never far behind the bird
    assert np.all(traj[:, 5] > traj[:, 2])  # pipe after next is further ahead


@pytest.mark.parametrize("diff", [EASYISH, HARDISH])
def test_observation_features_match_raw_state(diff):
    env = FlappyEnv(difficulty=diff)
    g = env.game
    height = g.floor_y - g.ceiling_y
    obs, _ = env.reset(seed=5)
    for _ in range(150):
        nxt, after = [p for p in env.pipes if not p.cleared][:2]
        # Room above + room below always equals the spare vertical space in the gap.
        assert obs[3] + obs[4] == pytest.approx((diff.pipe_gap - g.bird_height) / height, abs=1e-5)
        assert obs[2] == pytest.approx((nxt.x - g.bird_x) / g.screen_width, abs=1e-5)
        assert obs[5] - obs[2] == pytest.approx(diff.pipe_spacing / g.screen_width, abs=1e-5)
        assert obs[6] == pytest.approx((after.gap_center - env.bird_y) / height, abs=1e-5)
        bird_inside_gap_rows = env.bird_y - g.bird_height / 2 >= nxt.gap_top and \
            env.bird_y + g.bird_height / 2 <= nxt.gap_bottom
        assert bird_inside_gap_rows == (obs[3] >= -1e-6 and obs[4] >= -1e-6)
        obs, _, term, _, _ = env.step(lookahead_action(env))
        if term:
            break


def test_presets_are_ordered_and_valid():
    presets = load_presets()
    assert list(presets) == ["easy", "medium", "hard"]
    e, m, h = presets["easy"], presets["medium"], presets["hard"]
    assert e.pipe_gap > m.pipe_gap > h.pipe_gap
    assert e.pipe_spacing > m.pipe_spacing > h.pipe_spacing
    for d in presets.values():
        FlappyEnv(difficulty=d)  # raises if the preset does not fit the playfield


def test_default_difficulty_is_medium_preset():
    d = make_env(load_config()).difficulty
    m = load_presets()["medium"]
    assert (d.name, d.pipe_gap, d.pipe_spacing) == (m.name, m.pipe_gap, m.pipe_spacing)


def test_presets_only_change_gap_and_spacing():
    """Same seed under each preset: same physics, same gap-centre sequence, different gap/spacing."""
    envs = {name: FlappyEnv() for name in load_presets()}
    for name, d in load_presets().items():
        envs[name].reset(seed=21, options={"difficulty": d})
    first = [[p.gap_center for p in env.pipes] for env in envs.values()]
    assert all(c == first[0] for c in first)
    assert len({(e.game, e.rewards) for e in envs.values()}) == 1
    assert len({(e.difficulty.pipe_gap, e.difficulty.pipe_spacing) for e in envs.values()}) == 3


def test_unset_preset_values_raise(tmp_path):
    path = tmp_path / "presets.yaml"
    path.write_text("easy:\n  pipe_gap: null\n  pipe_spacing: 800\n")
    with pytest.raises(ValueError, match="unset"):
        load_presets(path)


def test_rgb_render_shape():
    pytest.importorskip("pygame")
    env = FlappyEnv(render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    env.close()
    assert frame.ndim == 3 and frame.shape[2] == 3
