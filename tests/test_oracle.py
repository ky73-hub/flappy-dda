from flappy_dda.env import DifficultyParams, FlappyEnv
from flappy_dda.env.heuristic import lookahead_action
from flappy_dda.env.oracle import gap_centers, max_pipes_feasible

TIGHT = DifficultyParams(pipe_gap=260, pipe_spacing=450, name="tight")


def test_gap_centers_match_env_generation():
    env = FlappyEnv()
    for diff in (TIGHT, DifficultyParams(360, 800)):
        env.reset(seed=4, options={"difficulty": diff})
        while len(env.pipes) < 8:
            for p in env.pipes:
                p.cleared = True
            env._ensure_pipes()
        assert [p.gap_center for p in env.pipes[:8]] == gap_centers(FlappyEnv(), 4, diff, 8)


def test_gap_centers_does_not_disturb_env():
    env = FlappyEnv()
    env.reset(seed=1)
    before = [p.gap_center for p in env.pipes]
    gap_centers(env, 99, TIGHT, 5)
    assert [p.gap_center for p in env.pipes] == before and env.difficulty != TIGHT


def test_default_setting_is_feasible():
    r = max_pipes_feasible(FlappyEnv(), seed=0, difficulty=DifficultyParams(300, 720), target_pipes=4)
    assert r.reached_target and r.max_pipes == 4


def test_impossible_gap_is_infeasible():
    # A gap barely taller than the bird cannot be threaded at these speeds.
    r = max_pipes_feasible(FlappyEnv(), seed=0, difficulty=DifficultyParams(50, 720), target_pipes=3)
    assert r.max_pipes == 0 and not r.reached_target


def test_oracle_upper_bounds_scripted_player():
    env = FlappyEnv()
    for seed in range(3):
        env.reset(seed=seed, options={"difficulty": TIGHT})
        while True:
            _, _, term, _, info = env.step(lookahead_action(env))
            if term or info["pipes_cleared"] >= 15:
                break
        bound = max_pipes_feasible(env, seed, TIGHT, target_pipes=15).max_pipes
        assert info["pipes_cleared"] <= bound
