"""Hand-written reference policies (not learned).

``lookahead_action`` is a scripted player that searches short action sequences against a
copy of the game physics. It is used for sanity checks (the game is winnable; collisions
and pipe counting behave) and, in Phase 1, as evidence that presets are playable. It reads
the env's raw state rather than the normalised observation.
"""

from __future__ import annotations

import numpy as np

from flappy_dda.env.flappy_env import FLAP, NOOP, FlappyEnv


def lookahead_action(env: FlappyEnv, horizon: int = 96, block: int = 6) -> int:
    """Return an action that keeps the bird alive for ``horizon`` frames, if one exists.

    Depth-first search over action sequences where a decision is made every ``block``
    frames (flap on the first frame of a block, or not). No-op is tried first, so the
    bird only flaps when it must. Returns NOOP if no surviving sequence is found.

    Defaults were chosen from a short pilot at the parent's difficulty: shorter horizons
    or coarser blocks occasionally steer into unrecoverable states.
    """
    env = env.unwrapped
    g = env.game
    half_w, half_h = g.bird_width / 2, g.bird_height / 2
    half_pw = g.pipe_width / 2
    pipes = [(p.x, p.gap_top, p.gap_bottom) for p in env.pipes]

    def collides(y: float, t: int) -> bool:
        top, bottom = y - half_h, y + half_h
        if bottom >= g.floor_y or top <= g.ceiling_y:
            return True
        shift = g.pipe_speed * t
        for x, gap_top, gap_bottom in pipes:
            px = x - shift
            if g.bird_x + half_w > px - half_pw and g.bird_x - half_w < px + half_pw:
                if top < gap_top or bottom > gap_bottom:
                    return True
        return False

    def roll(y: float, v: float, t: int, action: int):
        for i in range(block):
            if i == 0 and action == FLAP:
                v = g.flap_velocity
            v += g.gravity
            y += v
            if collides(y, t + i + 1):
                return None
        return y, v

    def survives(y: float, v: float, t: int) -> bool:
        if t >= horizon:
            return True
        for a in (NOOP, FLAP):
            nxt = roll(y, v, t, a)
            if nxt is not None and survives(nxt[0], nxt[1], t + block):
                return True
        return False

    for a in (NOOP, FLAP):
        nxt = roll(env.bird_y, env.bird_vel, 0, a)
        if nxt is not None and survives(nxt[0], nxt[1], block):
            return a
    return NOOP


def random_action(rng: np.random.Generator, flap_prob: float = 0.5) -> int:
    return FLAP if rng.random() < flap_prob else NOOP
