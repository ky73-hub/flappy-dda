"""Flappy Bird-style environment with difficulty controlled only by pipe gap and pipe spacing.

Ported from the parent project's ``FlappyBirdEnv`` (KishanYern/Personal-Game-Designer,
``FlappyBird_Python/flappy_update.py``) and rewritten for this study:

* Gymnasium API (``reset -> (obs, info)``, ``step -> (obs, reward, terminated, truncated, info)``).
* Pure-Python float physics; pygame is only imported when rendering.
* Pipe spacing is a horizontal distance in pixels (the parent spawned on a frame counter).
* A pipe counts as cleared once its right edge is behind the bird's left edge, i.e. when a
  collision with it is no longer possible (the parent used a speed-dependent x-window).
* Pipe gap centres come from the env's seeded RNG, one draw per pipe, so a given seed yields the
  same sequence of gap centres under every difficulty.
* Difficulty is supplied only through ``reset(options={"difficulty": ...})``; it cannot change
  while an episode is running.

Coordinates: x grows to the right, y grows downward. Units are pixels and frames.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

FLAP = 1
NOOP = 0

# Fixed scale used to normalise vertical velocity in observations. Falling from the
# ceiling to the floor under default gravity reaches roughly 21 px/frame.
VELOCITY_SCALE = 20.0


def _from_dict(cls, d: dict[str, Any] | None):
    """Build a dataclass from a dict, rejecting unknown keys."""
    d = dict(d or {})
    names = {f.name for f in fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**d)


@dataclass(frozen=True)
class DifficultyParams:
    """The only two parameters that vary between difficulty levels."""

    pipe_gap: float  # vertical opening between top and bottom pipe (px)
    pipe_spacing: float  # horizontal distance between consecutive pipe centres (px)
    name: str = "custom"

    def __post_init__(self):
        if self.pipe_gap <= 0 or self.pipe_spacing <= 0:
            raise ValueError(f"pipe_gap and pipe_spacing must be positive, got {self}")

    @classmethod
    def from_dict(cls, d: dict[str, Any], name: str | None = None) -> "DifficultyParams":
        d = dict(d)
        if name is not None:
            d["name"] = name
        return _from_dict(cls, d)


@dataclass(frozen=True)
class GameConfig:
    """Mechanics that stay fixed across every difficulty level and condition.

    Defaults reproduce the parent project's constants where they exist.
    """

    screen_width: float = 576.0
    floor_y: float = 900.0  # bird dies when its bottom reaches this
    ceiling_y: float = 0.0  # bird dies when its top reaches this (parent used -100, off-screen)
    bird_x: float = 100.0  # fixed horizontal position of the bird's centre
    bird_start_y: float = 450.0
    bird_width: float = 68.0
    bird_height: float = 48.0
    gravity: float = 0.25  # added to velocity every frame
    flap_velocity: float = -12.0  # velocity is set to this on flap, before gravity
    pipe_speed: float = 5.0  # px per frame
    pipe_width: float = 104.0
    first_pipe_x: float = 676.0  # centre x of the first pipe at reset
    gap_center_min: float = 250.0
    gap_center_max: float = 650.0
    max_steps: int | None = None  # truncate episodes after this many frames (None = never)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "GameConfig":
        return _from_dict(cls, d)


@dataclass(frozen=True)
class RewardConfig:
    """Per-frame rewards, frozen in Phase 2. (Parent: survive 0.1, pipe 1, pipe hit -1, boundary -5.)"""

    survive: float = 0.0
    pipe: float = 1.0  # replaces the survive reward on the frame a pipe is cleared
    pipe_collision: float = -1.0
    boundary_collision: float = -1.0  # floor or ceiling

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "RewardConfig":
        return _from_dict(cls, d)


DEFAULT_DIFFICULTY = DifficultyParams(pipe_gap=300.0, pipe_spacing=720.0, name="parent_default")


@dataclass
class Pipe:
    x: float  # centre x
    gap_center: float
    gap: float
    cleared: bool = False

    @property
    def gap_top(self) -> float:
        return self.gap_center - self.gap / 2

    @property
    def gap_bottom(self) -> float:
        return self.gap_center + self.gap / 2


class FlappyEnv(gym.Env):
    """Two actions (0 = no-op, 1 = flap); episode terminates on any collision.

    Observation (float32, 7 values). Vertical quantities are divided by the playfield
    height H, horizontal ones by the screen width W. "Next" is the first uncleared pipe;
    "after next" is the one behind it.
        0. bird y: (y - ceiling) / H, so 0 = ceiling and 1 = floor
        1. bird vertical velocity / VELOCITY_SCALE (positive = falling)
        2. dx to next pipe: (pipe centre x - bird x) / W
        3. room above: (bird top - next gap top) / H, positive while below the gap's top edge
        4. room below: (next gap bottom - bird bottom) / H, positive while above its bottom edge
        5. dx to pipe after next / W
        6. dy to the gap centre of the pipe after next: (centre - bird y) / H (positive = below)
    Features 3 + 4 sum to (gap - bird height) / H, so the gap size is visible to the agent.

    ``info`` carries ``pipes_cleared``, ``steps``, ``collision`` (None, "pipe", "floor",
    "ceiling") and ``difficulty`` (preset name).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 120}

    # Keep at least this many uncleared pipes generated ahead of the bird, so the
    # observation always describes a real pipe (even if it is still off-screen).
    LOOKAHEAD_PIPES = 2
    OBS_DIM = 7

    def __init__(
        self,
        game: GameConfig | None = None,
        rewards: RewardConfig | None = None,
        difficulty: DifficultyParams | None = None,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.game = game or GameConfig()
        self.rewards = rewards or RewardConfig()
        self._difficulty = difficulty or DEFAULT_DIFFICULTY
        self._validate_difficulty(self._difficulty)

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self._renderer = None

        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(self.OBS_DIM,), dtype=np.float32)

        self._episode_active = False
        self._reset_state()

    # ------------------------------------------------------------------ public API

    @property
    def difficulty(self) -> DifficultyParams:
        """Difficulty of the current (or most recent) episode. Read-only."""
        return self._difficulty

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if options and options.get("difficulty") is not None:
            diff = options["difficulty"]
            if isinstance(diff, dict):
                diff = DifficultyParams.from_dict(diff)
            self._validate_difficulty(diff)
            self._difficulty = diff
        self._reset_state()
        self._episode_active = True
        self._ensure_pipes()
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._get_info()

    def step(self, action):
        if not self._episode_active:
            raise RuntimeError("step() called on a finished episode; call reset() first")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}")
        g = self.game
        self.steps += 1

        # Bird physics (parent: velocity reset to flap power, then gravity, then move).
        if action == FLAP:
            self.bird_vel = g.flap_velocity
        self.bird_vel += g.gravity
        self.bird_y += self.bird_vel

        # Pipes scroll left; drop ones that have left the screen.
        for p in self.pipes:
            p.x -= g.pipe_speed
        self.pipes = [p for p in self.pipes if p.x + g.pipe_width / 2 > 0]

        self.collision = self._check_collision()
        terminated = self.collision is not None

        cleared_now = 0
        if not terminated:
            cleared_now = self._update_cleared()
            self.pipes_cleared += cleared_now
        self._ensure_pipes()  # after clearing, so LOOKAHEAD_PIPES uncleared pipes always exist

        r = self.rewards
        if terminated:
            reward = r.pipe_collision if self.collision == "pipe" else r.boundary_collision
        elif cleared_now:
            reward = r.pipe * cleared_now
        else:
            reward = r.survive

        truncated = (not terminated) and g.max_steps is not None and self.steps >= g.max_steps
        if terminated or truncated:
            self._episode_active = False

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), float(reward), terminated, truncated, self._get_info()

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from flappy_dda.env.render import Renderer

            self._renderer = Renderer(self, mode=self.render_mode)
        return self._renderer.draw()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def game_state(self) -> dict[str, Any]:
        """Raw (unnormalised) state, for heuristics, rendering, and tests."""
        nxt = self._next_pipe()
        return {
            "bird_y": self.bird_y,
            "bird_vel": self.bird_vel,
            "next_pipe_x": nxt.x,
            "next_gap_center": nxt.gap_center,
            "next_gap_top": nxt.gap_top,
            "next_gap_bottom": nxt.gap_bottom,
            "pipes": [asdict(p) for p in self.pipes],
        }

    # ------------------------------------------------------------------ internals

    def _validate_difficulty(self, d: DifficultyParams):
        g = self.game
        half = d.pipe_gap / 2
        if g.gap_center_min - half < g.ceiling_y or g.gap_center_max + half > g.floor_y:
            raise ValueError(
                f"pipe_gap={d.pipe_gap} does not fit inside the playfield for gap centres "
                f"in [{g.gap_center_min}, {g.gap_center_max}]"
            )
        if d.pipe_spacing <= g.pipe_width:
            raise ValueError(f"pipe_spacing={d.pipe_spacing} must exceed pipe_width={g.pipe_width}")

    def _reset_state(self):
        g = self.game
        self.bird_y = g.bird_start_y
        self.bird_vel = 0.0
        self.pipes: list[Pipe] = []
        self.steps = 0
        self.pipes_cleared = 0
        self.collision: str | None = None

    def _new_pipe(self, x: float) -> Pipe:
        center = float(self.np_random.uniform(self.game.gap_center_min, self.game.gap_center_max))
        return Pipe(x=x, gap_center=center, gap=self._difficulty.pipe_gap)

    def _ensure_pipes(self):
        if not self.pipes:
            self.pipes.append(self._new_pipe(self.game.first_pipe_x))
        while sum(not p.cleared for p in self.pipes) < self.LOOKAHEAD_PIPES:
            self.pipes.append(self._new_pipe(self.pipes[-1].x + self._difficulty.pipe_spacing))

    def _bird_box(self):
        g = self.game
        return (
            g.bird_x - g.bird_width / 2,
            g.bird_x + g.bird_width / 2,
            self.bird_y - g.bird_height / 2,
            self.bird_y + g.bird_height / 2,
        )

    def _check_collision(self) -> str | None:
        g = self.game
        left, right, top, bottom = self._bird_box()
        if bottom >= g.floor_y:
            return "floor"
        if top <= g.ceiling_y:
            return "ceiling"
        for p in self.pipes:
            p_left, p_right = p.x - g.pipe_width / 2, p.x + g.pipe_width / 2
            if right > p_left and left < p_right and (top < p.gap_top or bottom > p.gap_bottom):
                return "pipe"
        return None

    def _update_cleared(self) -> int:
        """Mark pipes whose trailing edge is behind the bird's trailing edge as cleared."""
        g = self.game
        bird_left = g.bird_x - g.bird_width / 2
        n = 0
        for p in self.pipes:
            if not p.cleared and p.x + g.pipe_width / 2 < bird_left:
                p.cleared = True
                n += 1
        return n

    def _next_pipe(self) -> Pipe:
        return next(p for p in self.pipes if not p.cleared)

    def _get_obs(self) -> np.ndarray:
        g = self.game
        height, width = g.floor_y - g.ceiling_y, g.screen_width
        upcoming = [p for p in self.pipes if not p.cleared]
        nxt, after = upcoming[0], upcoming[1]
        bird_top = self.bird_y - g.bird_height / 2
        bird_bottom = self.bird_y + g.bird_height / 2
        return np.array(
            [
                (self.bird_y - g.ceiling_y) / height,
                self.bird_vel / VELOCITY_SCALE,
                (nxt.x - g.bird_x) / width,
                (bird_top - nxt.gap_top) / height,
                (nxt.gap_bottom - bird_bottom) / height,
                (after.x - g.bird_x) / width,
                (after.gap_center - self.bird_y) / height,
            ],
            dtype=np.float32,
        )

    def _get_info(self) -> dict[str, Any]:
        return {
            "pipes_cleared": self.pipes_cleared,
            "steps": self.steps,
            "collision": self.collision,
            "difficulty": self._difficulty.name,
        }
