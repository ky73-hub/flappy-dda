"""Play the game yourself (SPACE / UP to flap, ESC to quit). Useful for manual playtests of presets.

Examples:
    python scripts/play.py
    python scripts/play.py --gap 250 --spacing 500
    python scripts/play.py --preset hard     # once presets.yaml is filled in (Phase 1)
"""

from __future__ import annotations

import argparse

import pygame

from flappy_dda.config import DEFAULT_CONFIG, load_config, load_presets, make_env
from flappy_dda.env.flappy_env import DifficultyParams


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--preset", default=None)
    ap.add_argument("--gap", type=float, default=None)
    ap.add_argument("--spacing", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    env = make_env(cfg, render_mode="human")
    diff = None
    if args.preset:
        diff = load_presets()[args.preset]
    elif args.gap or args.spacing:
        base = env.difficulty
        diff = DifficultyParams(args.gap or base.pipe_gap, args.spacing or base.pipe_spacing, name="manual")

    episode = 0
    env.reset(seed=args.seed, options={"difficulty": diff})
    while True:
        action = 0
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                env.close()
                return
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_SPACE, pygame.K_UP):
                action = 1
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print(f"episode {episode}: {info['pipes_cleared']} pipes ({info['collision']})")
            episode += 1
            pygame.time.wait(600)
            env.reset(seed=args.seed + episode)


if __name__ == "__main__":
    main()
