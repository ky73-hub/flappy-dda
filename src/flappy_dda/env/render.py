"""Minimal pygame renderer using plain shapes (for debugging, demos, and manual playtests).

Only imported when an env is created with a render_mode, so headless training never needs a display.
"""

from __future__ import annotations

import numpy as np

SKY = (30, 34, 48)
PIPE = (72, 160, 120)
PIPE_EDGE = (40, 100, 75)
GROUND = (90, 70, 50)
BIRD = (240, 190, 60)
TEXT = (235, 235, 235)


class Renderer:
    def __init__(self, env, mode: str):
        import pygame

        self.pygame = pygame
        self.env = env
        self.mode = mode
        g = env.game
        self.width = int(g.screen_width)
        self.height = int(g.floor_y + 80)  # playfield plus a ground strip
        pygame.init()
        if mode == "human":
            self.surface = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("flappy-dda")
            self.clock = pygame.time.Clock()
        else:
            self.surface = pygame.Surface((self.width, self.height))
            self.clock = None
        self.font = pygame.font.Font(None, 56)

    def draw(self):
        pg = self.pygame
        env, g = self.env, self.env.game
        s = self.surface
        s.fill(SKY)

        for p in env.pipes:
            left = int(p.x - g.pipe_width / 2)
            w = int(g.pipe_width)
            top_rect = pg.Rect(left, int(g.ceiling_y), w, int(p.gap_top - g.ceiling_y))
            bot_rect = pg.Rect(left, int(p.gap_bottom), w, int(g.floor_y - p.gap_bottom))
            for r in (top_rect, bot_rect):
                pg.draw.rect(s, PIPE, r)
                pg.draw.rect(s, PIPE_EDGE, r, 3)

        pg.draw.rect(s, GROUND, pg.Rect(0, int(g.floor_y), self.width, self.height - int(g.floor_y)))

        bird = pg.Rect(0, 0, int(g.bird_width), int(g.bird_height))
        bird.center = (int(g.bird_x), int(env.bird_y))
        pg.draw.ellipse(s, BIRD, bird)

        label = f"{env.pipes_cleared}   [{env.difficulty.name}]"
        s.blit(self.font.render(label, True, TEXT), (20, 20))

        if self.mode == "human":
            pg.event.pump()
            pg.display.flip()
            self.clock.tick(env.metadata["render_fps"])
            return None
        return np.transpose(pg.surfarray.array3d(s), (1, 0, 2))

    def close(self):
        if self.mode == "human":
            self.pygame.display.quit()
