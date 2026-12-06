import numpy as np
import pytest
import torch

from flappy_dda.env import FlappyEnv
from flappy_dda.player import DQNAgent, DQNConfig, ReplayBuffer

SMALL = DQNConfig(buffer_size=500, batch_size=16, learning_starts=32, target_update_interval=50, eps_decay_steps=100)


def test_network_output_shape():
    agent = DQNAgent(4, 2, SMALL, seed=0)
    assert agent.q_values(np.zeros(4, np.float32)).shape == (1, 2)
    assert agent.q_values(np.zeros((5, 4), np.float32)).shape == (5, 2)


def test_replay_buffer_wraps_and_samples():
    buf = ReplayBuffer(10, 4, np.random.default_rng(0))
    for i in range(25):
        buf.add(np.full(4, i), i % 2, float(i), np.full(4, i + 1), i % 7 == 0)
    assert len(buf) == 10
    obs, a, r, nxt, term = buf.sample(32)
    assert obs.shape == (32, 4) and a.shape == (32,)
    assert set(r.astype(int)) <= set(range(15, 25))  # only the 10 most recent remain
    assert np.allclose(nxt - obs, 1)


def test_epsilon_schedule_is_linear_in_env_steps():
    agent = DQNAgent(4, 2, SMALL, seed=0)
    assert agent.epsilon == pytest.approx(1.0)
    agent.env_steps = 50
    assert agent.epsilon == pytest.approx(0.525)
    agent.env_steps = 10_000
    assert agent.epsilon == pytest.approx(0.05)


def test_greedy_act_is_argmax():
    agent = DQNAgent(4, 2, SMALL, seed=0)
    obs = np.random.default_rng(0).normal(size=(20, 4)).astype(np.float32)
    q = agent.q_values(obs)
    assert [agent.act(o, greedy=True) for o in obs] == list(q.argmax(1))


def test_same_seed_same_init():
    a, b = DQNAgent(4, 2, SMALL, seed=5), DQNAgent(4, 2, SMALL, seed=5)
    c = DQNAgent(4, 2, SMALL, seed=6)
    x = np.ones(4, np.float32)
    assert np.allclose(a.q_values(x), b.q_values(x))
    assert not np.allclose(a.q_values(x), c.q_values(x))


def test_training_on_env_transitions_updates_and_syncs_target():
    env = FlappyEnv()
    agent = DQNAgent(env.observation_space.shape[0], 2, SMALL, seed=0)
    before = [p.clone() for p in agent.policy_net.parameters()]
    obs, _ = env.reset(seed=0)
    losses = []
    for _ in range(200):
        a = agent.act(obs)
        nxt, r, term, trunc, _ = env.step(a)
        loss = agent.observe(obs, a, r, nxt, term)
        if loss is not None:
            losses.append(loss)
        obs = nxt if not (term or trunc) else env.reset()[0]
    assert agent.env_steps == 200
    assert len(losses) == 200 - SMALL.learning_starts + 1
    assert all(np.isfinite(losses))
    assert any(not torch.equal(b, p) for b, p in zip(before, agent.policy_net.parameters()))
    # 200 is a multiple of target_update_interval, so the target was just synced.
    for p, t in zip(agent.policy_net.parameters(), agent.target_net.parameters()):
        assert torch.equal(p, t)


def test_terminal_transitions_do_not_bootstrap():
    cfg = DQNConfig(buffer_size=10, batch_size=4, learning_starts=1, gamma=0.99, lr=1e-2)
    agent = DQNAgent(2, 2, cfg, seed=0)
    # Single terminal transition with reward -1: Q(s, a) should move toward -1, ignoring next state.
    s = np.array([0.3, -0.2], np.float32)
    for _ in range(4):
        agent.buffer.add(s, 0, -1.0, s, True)
    for _ in range(300):
        agent.update()
    assert agent.q_values(s)[0, 0] == pytest.approx(-1.0, abs=0.05)


def test_save_load_roundtrip(tmp_path):
    agent = DQNAgent(4, 2, SMALL, seed=0)
    agent.env_steps = 123
    path = tmp_path / "ckpt.pt"
    agent.save(path)
    loaded = DQNAgent.load(path)
    x = np.linspace(-1, 1, 4).astype(np.float32)
    assert np.allclose(agent.q_values(x), loaded.q_values(x))
    assert loaded.env_steps == 123 and loaded.cfg == agent.cfg
