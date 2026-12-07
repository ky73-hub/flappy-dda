"""Demo video: the Q-learning difficulty controller at work in a real training run.

For a few moments in one training run, the video shows:
  - left: the player (the DQN checkpoint saved just before that moment) playing greedily at the
    level the controller had chosen;
  - right: what the controller saw (the logged 5-episode training window, its mean against the
    target band, the state), its Q-values for that state (from the nearest logged Q-table snapshot),
    and the level it actually chose next, plus a timeline of the run's levels with a cursor.

Everything comes from the run's logs and checkpoints; nothing is staged. The gameplay is an
illustration of the player at that checkpoint, while the controller panel shows the real training
window that drove the real decision.

    python scripts/make_demo.py results/phase4/p4_qlearn_s1_* --out docs/demo/controller_demo.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from flappy_dda.analysis import Window, decision_table, load_windows  # noqa: E402
from flappy_dda.config import load_config, load_presets, make_env  # noqa: E402
from flappy_dda.difficulty import LEVELS  # noqa: E402
from flappy_dda.player import DQNAgent  # noqa: E402

W, H, FPS = 1280, 720, 60
GIF_EVERY = 4
LEVEL_RGB = {"easy": (132, 185, 243), "medium": (37, 125, 224), "hard": (15, 74, 150)}
BG, PANEL, TEXT, TEXT_2, GRID, ACCENT = (250, 250, 250), (255, 255, 255), (25, 25, 25), (102, 102, 102), \
    (220, 220, 220), (244, 114, 48)
PERF_TEXT = {"below": "below the band: too hard", "inside": "inside the band: challenging",
             "above": "above the band: too easy"}


def pick(windows: list[Window], min_step: int, level: str | None, perf: str | None, nxt: str | None) -> Window:
    for w in windows:
        if w.start >= min_step and (level is None or w.level == level) and (perf is None or w.perf == perf) \
                and (nxt is None or w.next_level == nxt):
            return w
    raise SystemExit(f"no window after {min_step} with level={level} perf={perf} next={nxt}")


class Painter:
    def __init__(self):
        pygame.init()
        self.screen = pygame.Surface((W, H))
        self._fonts: dict[int, pygame.font.Font] = {}

    def font(self, size: int) -> pygame.font.Font:
        if size not in self._fonts:
            self._fonts[size] = pygame.font.Font(None, size)
        return self._fonts[size]

    def text(self, s, size, xy, color=TEXT, anchor="topleft"):
        img = self.font(size).render(s, True, color)
        r = img.get_rect(**{anchor: xy})
        self.screen.blit(img, r)
        return r

    def chip(self, level, xy, size=30):
        img = self.font(size).render(level.upper(), True, (255, 255, 255))
        r = img.get_rect(topleft=(xy[0] + 10, xy[1] + 5))
        pygame.draw.rect(self.screen, LEVEL_RGB[level], r.inflate(20, 10), border_radius=6)
        self.screen.blit(img, r)
        return r.inflate(20, 10)


def draw_panel(p: Painter, run_name, w: Window, ckpt_step, total, q_snapshot, q_step, windows, explored, low, high):
    s = p.screen
    x0 = 450
    pygame.draw.rect(s, PANEL, (x0, 0, W - x0, H))
    p.text("Q-learning difficulty controller, real training run", 36, (x0 + 30, 22))
    p.text(run_name, 22, (x0 + 30, 58), TEXT_2)

    # progress
    frac = w.end / total
    p.text(f"Training progress: {w.end:,} / {total:,} frames", 26, (x0 + 30, 92))
    pygame.draw.rect(s, GRID, (x0 + 30, 120, 760, 8), border_radius=4)
    pygame.draw.rect(s, TEXT_2, (x0 + 30, 120, int(760 * frac), 8), border_radius=4)
    p.text(f"Left: the player (DQN checkpoint at {ckpt_step // 1000}k frames) playing the level the controller chose",
           22, (x0 + 30, 138), TEXT_2)

    # what the controller saw
    y = 180
    p.text("The controller saw the last 5 training episodes at", 26, (x0 + 30, y))
    p.chip(w.level, (x0 + 520, y - 6), 26)
    p.text("pipes cleared:  " + "   ".join(str(v) for v in w.pipes) + f"     mean {w.mean:.1f}", 30, (x0 + 30, y + 34))

    # band bar
    y = 262
    bx, bw, vmax = x0 + 30, 760, 20.0
    pygame.draw.rect(s, GRID, (bx, y, bw, 18), border_radius=9)
    lo_x, hi_x = bx + int(bw * low / vmax), bx + int(bw * high / vmax)
    pygame.draw.rect(s, (205, 226, 250), (lo_x, y, hi_x - lo_x, 18))
    mx = bx + int(bw * min(w.mean, vmax) / vmax)
    pygame.draw.circle(s, ACCENT, (mx, y + 9), 11)
    pygame.draw.circle(s, (255, 255, 255), (mx, y + 9), 11, 2)
    for v in (0, low, high, vmax):
        p.text(f"{v:g}" + ("+" if v == vmax else ""), 22, (bx + int(bw * v / vmax), y + 24), TEXT_2, "midtop")
    p.text(f"target band [{low:g}, {high:g}]", 22, ((lo_x + hi_x) // 2, y - 4), TEXT_2, "midbottom")
    p.text(f"State: {w.level} / {PERF_TEXT[w.perf]} / trend {w.trend}", 30, (x0 + 30, y + 52))

    # Q-values
    y = 372
    p.text(f"Q-values for this state (Q-table at {q_step // 1000}k frames):", 26, (x0 + 30, y))
    if q_snapshot is not None:
        qs = q_snapshot
        qmin, qmax = min(0.0, float(qs.min())), max(0.0, float(qs.max()))
        if qmax - qmin < 1.0:  # keep tiny values visually tiny
            qmax = qmin + 1.0
        best = int(np.argmax(qs)) if np.any(qs != 0) else None
        for i, lvl in enumerate(LEVELS):
            yy = y + 32 + i * 32
            p.text(lvl.capitalize(), 26, (x0 + 30, yy))
            span = qmax - qmin
            zero_x = x0 + 140 + int(400 * (0 - qmin) / span)
            end_x = x0 + 140 + int(400 * (qs[i] - qmin) / span)
            pygame.draw.rect(s, LEVEL_RGB[lvl], (min(zero_x, end_x), yy, max(2, abs(end_x - zero_x)), 20),
                             border_radius=3)
            p.text(f"{qs[i]:+.2f}" + ("  (best)" if i == best else ""), 22, (x0 + 560, yy + 2), TEXT_2)

    # decision
    y = 500
    p.text("Decision for the next 5 episodes:", 30, (x0 + 30, y))
    if w.next_level:
        r = p.chip(w.next_level, (x0 + 400, y - 6), 30)
        move = "stay" if w.next_level == w.level else (
            "harder" if LEVELS.index(w.next_level) > LEVELS.index(w.level) else "easier")
        if q_snapshot is not None and not np.any(q_snapshot != 0):
            how = "  (all Q-values 0: random pick)"
        else:
            how = "  (random exploration, 10% of decisions)" if explored else "  (greedy choice)"
        note = move + how
        p.text(note, 26, (r.right + 14, y), TEXT_2)

    # timeline of levels
    y = 580
    p.text("Level chosen for each 5-episode window over the whole run", 22, (x0 + 30, y), TEXT_2)
    tx, tw, th = x0 + 30, 760, 34
    for win in windows:
        a = tx + int(tw * win.start / total)
        b = tx + int(tw * win.end / total)
        pygame.draw.rect(s, LEVEL_RGB[win.level], (a, y + 24, max(1, b - a + 1), th))
    cx = tx + int(tw * frac)
    pygame.draw.line(s, ACCENT, (cx, y + 18), (cx, y + 24 + th + 6), 4)
    for i, lvl in enumerate(LEVELS):
        lx = tx + i * 120
        pygame.draw.rect(s, LEVEL_RGB[lvl], (lx, y + 70, 16, 16), border_radius=3)
        p.text(lvl.capitalize(), 22, (lx + 22, y + 70), TEXT_2)
    p.text("0", 22, (tx, y + 24 + th + 4), TEXT_2, "topleft")
    p.text(f"{total // 1000}k frames", 22, (tx + tw, y + 24 + th + 4), TEXT_2, "topright")


def card(p: Painter, lines: list[tuple[str, int, tuple]]):
    p.screen.fill(BG)
    y = H // 2 - sum(size + 14 for _, size, _ in lines) // 2
    for s, size, color in lines:
        p.text(s, size, (W // 2, y), color, "midtop")
        y += size + 14


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/demo/controller_demo.mp4"))
    ap.add_argument("--seconds", type=float, default=8.0, help="max gameplay seconds per moment")
    ap.add_argument("--gif", action="store_true", help="also write a small GIF next to the MP4")
    args = ap.parse_args()

    import imageio.v2 as imageio

    cfg = load_config(args.run_dir / "config.yaml")
    cp = cfg["train"]["controller_params"]
    low, high, window, tol = cp["low"], cp["high"], cp.get("window", 5), cp.get("trend_tolerance", 1.0)
    total = int(cfg["train"]["total_steps"])
    windows = load_windows(args.run_dir, window, low, high, tol)
    ckpts = {int(f.stem.split("_")[1]): f for f in (args.run_dir / "checkpoints").glob("step_*.pt")}
    snaps = [json.loads(line) for line in open(args.run_dir / "controller.jsonl")]
    presets = load_presets()
    m = re.search(r"_s(\d+)_\d{8}-\d{6}", args.run_dir.name)
    seed = int(m.group(1)) if m else int(cfg.get("seed", 0))

    def moves(level, perf):
        nxt = [w.next_level for w in windows if w.level == level and w.perf == perf and w.next_level]
        up = sum(LEVELS.index(n) > LEVELS.index(level) for n in nxt)
        down = sum(LEVELS.index(n) < LEVELS.index(level) for n in nxt)
        return up, down, len(nxt) - up - down, len(nxt)

    e_up, _, _, e_n = moves("easy", "above")
    _, h_down, h_stay, h_n = moves("hard", "below")
    _, _, m_stay, m_n = moves("medium", "inside")
    moments = [  # (min start frame, level, perf, next level, caption)
        (0, "easy", "below", "easy", "Early on, the player crashes almost at once, so the controller keeps it on Easy."),
        (250_000, "easy", "above", "medium",
         f"Easy is too easy, so it moves up (in this run: up after {e_up} of {e_n} such windows)."),
        (300_000, "hard", "below", "easy",
         f"Hard is too hard, so it backs off. But in this run it stayed after {h_stay} of {h_n} such windows."),
        (450_000, "medium", "inside", "medium",
         f"Medium is in the band, so it keeps the challenge (stayed after {m_stay} of {m_n} such windows)."),
        (850_000, None, None, None, "Late in training: the player at 850k+ frames."),
    ]
    p = Painter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    gif_frames, emitted = [], [0]

    def emit(n=1):
        frame = np.transpose(pygame.surfarray.array3d(p.screen), (1, 0, 2))
        for _ in range(n):
            writer.append_data(frame)
            if args.gif and emitted[0] % GIF_EVERY == 0:  # 15 fps, half size
                gif_frames.append(np.ascontiguousarray(frame[::2, ::2]))
            emitted[0] += 1

    card(p, [("Does the difficulty controller respond to the player?", 44, TEXT),
             ("A DQN learns the game while a tabular Q-learning controller picks Easy, Medium or Hard", 30, TEXT_2),
             ("every 5 training episodes, aiming for a 5-episode mean of 2 to 8 pipes.", 30, TEXT_2),
             (f"Replayed from a real training run: {args.run_dir.name}", 26, TEXT_2)])
    emit(FPS * 4)

    for min_step, level, perf, nxt, caption in moments:
        w = pick(windows, min_step, level, perf, nxt)
        ck_step = max([s for s in ckpts if s <= w.start] or [min(ckpts)])
        agent = DQNAgent.load(ckpts[ck_step])
        snap = max([sn for sn in snaps if sn["step"] <= w.end] or snaps[:1], key=lambda sn: sn["step"])
        q = np.array(snap["q"])[LEVELS.index(w.level), ["below", "inside", "above"].index(w.perf),
                                ["down", "flat", "up"].index(w.trend)] if "q" in snap else None
        explored = (q is not None and w.next_level is not None and np.any(q != 0)
                    and LEVELS.index(w.next_level) not in np.flatnonzero(q == q.max()))

        env = make_env(cfg, render_mode="rgb_array")
        obs, _ = env.reset(seed=seed * 1_000_003 + w.idx * window, options={"difficulty": presets[w.level]})
        n_frames, done, info = int(args.seconds * FPS), False, {"pipes_cleared": 0}
        for t in range(n_frames):
            if not done:
                obs, _, term, trunc, info = env.step(int(agent.q_values(obs).argmax()))
                done = term or trunc
            game = env.render()
            surf = pygame.surfarray.make_surface(np.transpose(game, (1, 0, 2)))
            scale = H / surf.get_height()
            surf = pygame.transform.smoothscale(surf, (int(surf.get_width() * scale), H))
            p.screen.fill(BG)
            p.screen.blit(surf, (0, 0))
            if done:
                shade = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
                shade.fill((0, 0, 0, 110))
                p.screen.blit(shade, (0, 0))
                p.text(f"crashed after {info['pipes_cleared']} pipes", 36, (surf.get_width() // 2, H // 2),
                       (255, 255, 255), "center")
            draw_panel(p, f"{args.run_dir.name}  (seed {seed})", w, ck_step, total, q, snap["step"], windows,
                       explored, low, high)
            pygame.draw.rect(p.screen, (255, 248, 235), (450, 676, W - 450, 44))
            p.text(caption, 26, (450 + 30, 688), TEXT)
            emit()
            if done and t > 0 and t >= n_frames - 1:
                break
            if done and t < n_frames - FPS * 1.5:  # hold the crash frame briefly, then move on
                emit(int(FPS * 1.5))
                break
        env.close()

    # Closing card: decision rates pooled over every seed of this condition in the same results folder.
    prefix = re.sub(r"_s\d+_\d{8}-\d{6}.*$", "", args.run_dir.name)
    sibs = sorted(args.run_dir.parent.glob(f"{prefix}_s*"))
    import pandas as pd

    dt = pd.concat([decision_table(load_windows(d, window, low, high, tol)) for d in sibs])

    def rate(level, perf, move):
        sub = dt[(dt.level == level) & (dt.perf == perf)]
        return f"{(sub.move == move).mean():.0%}"

    card(p, [(f"What the controller did, pooled over {len(sibs)} training runs", 40, TEXT),
             (f"Easy too easy: moved up {rate('easy', 'above', 'harder')} of the time.", 30, TEXT_2),
             (f"Medium too hard: backed off only {rate('medium', 'below', 'easier')}; "
              f"Hard too hard: backed off {rate('hard', 'below', 'easier')}.", 30, TEXT_2),
             ("It learned to raise the difficulty, but mostly not to lower it.", 30, TEXT),
             ("Its players end up much better on Easy and slightly better on Hard,", 30, TEXT_2),
             ("but not better on Medium than players trained only on Medium.", 30, TEXT_2)])
    emit(FPS * 5)
    writer.close()
    print(f"wrote {args.out}")
    if args.gif:
        gif = args.out.with_suffix(".gif")
        imageio.mimsave(gif, gif_frames, duration=GIF_EVERY / FPS, loop=0)
        print(f"wrote {gif}")


if __name__ == "__main__":
    main()
