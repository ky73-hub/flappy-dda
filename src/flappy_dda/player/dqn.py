"""DQN player: small MLP over normalised state features, replay buffer, target network.

Ported from the parent project's ``dqn_agent.py`` (KishanYern/Personal-Game-Designer).
Kept: 128-64 ReLU MLP, Adam, Double-DQN targets, Huber loss, gradient-norm clipping.
Changed for this study:

* Exploration and target-network updates are scheduled in environment steps, not
  episodes, so training budgets are comparable across difficulty levels (episodes on
  easier settings last longer).
* Bootstrapping uses ``terminated`` only; time-limit truncation still bootstraps.
* All randomness comes from generators seeded at construction, for reproducible runs.
* Replay is a preallocated NumPy ring buffer; device defaults to CPU (the net is tiny).
* Checkpoints store the full training state (both nets, optimiser, step counter).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DQNConfig:
    hidden_sizes: tuple[int, ...] = (128, 64)  # (parent)
    lr: float = 1e-4  # (parent)
    gamma: float = 0.99  # (parent)
    buffer_size: int = 50_000  # (parent)
    batch_size: int = 64  # (parent)
    learning_starts: int = 1_000  # env steps collected before updates begin
    train_freq: int = 1  # env steps per gradient update (parent: every step)
    target_update_interval: int = 1_000  # env steps (parent: every 50 episodes)
    eps_start: float = 1.0  # (parent)
    eps_end: float = 0.05  # (parent)
    eps_decay_steps: int = 100_000  # linear decay over env steps (parent: 5000 episodes)
    # Probability that an exploratory (random) action is action 1 = flap. 0.5 is uniform
    # epsilon-greedy; lower values explore without flying straight into the ceiling.
    explore_flap_prob: float = 0.5
    double_dqn: bool = True  # (parent)
    grad_clip: float = 1.0  # (parent)
    device: str = "cpu"

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "DQNConfig":
        d = dict(d or {})
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown DQNConfig keys: {sorted(unknown)}")
        if "hidden_sizes" in d:
            d["hidden_sizes"] = tuple(d["hidden_sizes"])
        return cls(**d)


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes=(128, 64)):
        super().__init__()
        layers: list[nn.Module] = []
        prev = obs_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-size ring buffer of (obs, action, reward, next_obs, terminated)."""

    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.capacity = capacity
        self.rng = rng
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = float(terminated)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (
            self.obs[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_obs[idx],
            self.terminated[idx],
        )


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, config: DQNConfig | None = None, seed: int = 0):
        self.cfg = config or DQNConfig()
        self.obs_dim = int(obs_dim)  # plain ints, so checkpoints load with torch.load(weights_only=True)
        self.n_actions = int(n_actions)
        self.device = torch.device(self.cfg.device)
        self.rng = np.random.default_rng(seed)

        # Seed network init independently of global torch state.
        torch_gen_state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        self.policy_net = QNetwork(self.obs_dim, self.n_actions, self.cfg.hidden_sizes).to(self.device)
        torch.random.set_rng_state(torch_gen_state)
        self.target_net = QNetwork(self.obs_dim, self.n_actions, self.cfg.hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.cfg.lr)
        self.buffer = ReplayBuffer(self.cfg.buffer_size, self.obs_dim, self.rng)
        self.env_steps = 0
        self.updates = 0

    # -------------------------------------------------------------- acting

    @property
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.env_steps / max(1, c.eps_decay_steps))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
            return self.policy_net(x.unsqueeze(0) if x.ndim == 1 else x).cpu().numpy()

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            if self.n_actions == 2:
                return int(self.rng.random() < self.cfg.explore_flap_prob)
            return int(self.rng.integers(self.n_actions))
        return int(self.q_values(obs)[0].argmax())

    # -------------------------------------------------------------- learning

    def observe(self, obs, action, reward, next_obs, terminated: bool) -> float | None:
        """Store one transition, advance the step counter, and train if due.

        Returns the loss when a gradient update happened, else None.
        """
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.env_steps += 1
        loss = None
        c = self.cfg
        if self.env_steps >= c.learning_starts and len(self.buffer) >= c.batch_size:
            if self.env_steps % c.train_freq == 0:
                loss = self.update()
        if self.env_steps % c.target_update_interval == 0:
            self.sync_target()
        return loss

    def update(self) -> float:
        c = self.cfg
        obs, actions, rewards, next_obs, terminated = (
            torch.as_tensor(a, device=self.device) for a in self.buffer.sample(c.batch_size)
        )
        q = self.policy_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if c.double_dqn:
                next_a = self.policy_net(next_obs).argmax(1, keepdim=True)
                next_q = self.target_net(next_obs).gather(1, next_a).squeeze(1)
            else:
                next_q = self.target_net(next_obs).max(1).values
            target = rewards + (1.0 - terminated) * c.gamma * next_q
        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=c.grad_clip)
        self.optimizer.step()
        self.updates += 1
        return float(loss.item())

    def sync_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    # -------------------------------------------------------------- checkpoints

    def save(self, path: str | Path):
        torch.save(
            {
                "config": asdict(self.cfg),
                "obs_dim": self.obs_dim,
                "n_actions": self.n_actions,
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "env_steps": self.env_steps,
                "updates": self.updates,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "DQNAgent":
        """Restore networks, optimiser, and counters (the replay buffer is not saved)."""
        ckpt = torch.load(path, map_location=device)
        cfg = DQNConfig.from_dict({**ckpt["config"], "device": device})
        agent = cls(ckpt["obs_dim"], ckpt["n_actions"], cfg)
        agent.policy_net.load_state_dict(ckpt["policy_net"])
        agent.target_net.load_state_dict(ckpt["target_net"])
        agent.optimizer.load_state_dict(ckpt["optimizer"])
        agent.env_steps = ckpt["env_steps"]
        agent.updates = ckpt["updates"]
        return agent
