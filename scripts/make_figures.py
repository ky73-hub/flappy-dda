"""Concept figures for the poster and paper: difficulty presets drawn to scale, and the two-agent loop.

    python scripts/make_figures.py --out docs/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

import glob  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flappy_dda.analysis import decision_table, load_windows  # noqa: E402
from flappy_dda.config import load_presets  # noqa: E402
from flappy_dda.env import FlappyEnv  # noqa: E402
from flappy_dda.env.oracle import gap_centers  # noqa: E402

LEVEL_COLORS = {"easy": "#84b9f3", "medium": "#257de0", "hard": "#0f4a96"}
ACCENT = "#f47230"
FIG_SCALE = 1.0  # < 1 shrinks figures while keeping font sizes (larger relative text, for the poster)
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#d9d9d9", "#f7f7f7"


def presets_figure(out: Path, seed: int = 900_000_000, view: float = 1620.0):
    env = FlappyEnv()
    g = env.game
    presets = load_presets()
    fig, axes = plt.subplots(1, 3, figsize=(12 * FIG_SCALE, 3.0 * FIG_SCALE + 0.4 * (1 - FIG_SCALE)),
                             constrained_layout=True)
    for ax, (name, d) in zip(axes, presets.items()):
        n = int(view // d.pipe_spacing) + 2
        centers = gap_centers(env, seed, d, n)
        ax.add_patch(Rectangle((0, 0), view, g.floor_y, color=SURFACE, zorder=0))
        ax.add_patch(Rectangle((0, 0), g.screen_width, g.floor_y, facecolor="none", edgecolor=TEXT_2,
                               linewidth=1.2, linestyle=(0, (4, 3)), zorder=4))
        for i, c in enumerate(centers):
            x = g.first_pipe_x + i * d.pipe_spacing
            if x - g.pipe_width / 2 > view:
                break
            left = x - g.pipe_width / 2
            top, bottom = c - d.pipe_gap / 2, c + d.pipe_gap / 2
            for y0, h in ((0, top), (bottom, g.floor_y - bottom)):
                ax.add_patch(Rectangle((left, y0), g.pipe_width, h, color=LEVEL_COLORS[name], zorder=2))
            if i == 0:  # annotate the gap on the first pipe
                ax.annotate("", (x + 75, top), (x + 75, bottom),
                            arrowprops=dict(arrowstyle="<->", color=TEXT, lw=1.3))
                ax.text(x + 90, c, f"gap\n{d.pipe_gap:.0f} px", va="center", fontsize=8.5, color=TEXT)
        x0, x1 = g.first_pipe_x, g.first_pipe_x + d.pipe_spacing
        ax.annotate("", (x0, g.floor_y - 30), (x1, g.floor_y - 30),
                    arrowprops=dict(arrowstyle="<->", color=TEXT, lw=1.3), zorder=5)
        ax.text((x0 + x1) / 2, g.floor_y - 45, f"spacing {d.pipe_spacing:.0f} px", ha="center", va="bottom",
                fontsize=8.5, color=TEXT, zorder=5, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
        ax.add_patch(Ellipse((g.bird_x, g.bird_start_y), g.bird_width, g.bird_height, color=ACCENT, zorder=3))
        ax.set_xlim(0, view)
        ax.set_ylim(g.floor_y, 0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{name.capitalize()}", loc="left", fontsize=12, color=TEXT, fontweight="bold")
    for ax in axes:
        ax.text(g.screen_width / 2, 25, "visible screen", ha="center", va="top", fontsize=7.5, color=TEXT_2,
                zorder=5)
    if FIG_SCALE >= 1:
        fig.suptitle("Difficulty presets, drawn to scale on the same seed: only the gap and the spacing change",
                     fontsize=11, color=TEXT, x=0.01, ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"presets.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def box(ax, xy, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="white",
                                edgecolor=color, linewidth=2.2, zorder=2))
    ax.text(xy[0] + w / 2, xy[1] + h - 0.17, title, ha="center", va="top", fontsize=12, fontweight="bold",
            color=TEXT, zorder=3)
    ax.text(xy[0] + w / 2, xy[1] + h - 0.52, body, ha="center", va="top", fontsize=9.5, color=TEXT_2,
            zorder=3, linespacing=1.4)


def arrow(ax, a, b, label, color=TEXT, rad=0.0, label_xy=None, ha="center"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=color, lw=1.8,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))
    if label:
        lx, ly = label_xy or ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        ax.text(lx, ly, label, ha=ha, va="center", fontsize=9, color=TEXT, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))


def system_figure(out: Path):
    fig, ax = plt.subplots(figsize=(10, 4.6), constrained_layout=True)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    medium = LEVEL_COLORS["medium"]
    box(ax, (3.6, 1.55), 2.8, 1.5, "Game environment",
        "Flappy Bird-style, fixed physics\ndifficulty = (pipe gap, pipe spacing)\nEasy / Medium / Hard", medium)
    box(ax, (0.1, 1.55), 2.6, 1.5, "Player: DQN",
        "MLP 7 → 128 → 64 → 2\nexperience replay, Double DQN\nacts every 2 frames", ACCENT)
    box(ax, (7.3, 1.55), 2.6, 1.5, "Difficulty controller",
        "tabular Q-learning\n27 states → {Easy, Medium, Hard}\n(or fixed / threshold rule)", LEVEL_COLORS["hard"])
    # inner loop: player <-> game, every 2 frames
    arrow(ax, (2.75, 2.75), (3.55, 2.75), "", ACCENT)
    arrow(ax, (3.55, 1.85), (2.75, 1.85), "", ACCENT)
    ax.text(3.15, 3.0, "flap / no-op", ha="center", fontsize=9, color=TEXT)
    ax.text(3.15, 1.6, "7 features,\nreward", ha="center", va="top", fontsize=9, color=TEXT)
    # outer loop: game -> controller, controller -> game, every 5 episodes
    arrow(ax, (6.45, 2.75), (7.25, 2.75), "", LEVEL_COLORS["hard"])
    arrow(ax, (7.25, 1.85), (6.45, 1.85), "", LEVEL_COLORS["hard"])
    ax.text(6.85, 3.0, "pipes cleared\nper episode", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.text(6.85, 1.6, "next level\n(between episodes)", ha="center", va="top", fontsize=9, color=TEXT)
    ax.text(1.4, 3.35, "Inner loop: every frame", ha="center", fontsize=10, color=ACCENT, fontweight="bold")
    ax.text(8.6, 3.35, "Outer loop: every 5 episodes", ha="center", fontsize=10, color=LEVEL_COLORS["hard"],
            fontweight="bold")
    # evaluation
    ax.add_patch(FancyBboxPatch((2.2, 0.1), 7.6, 0.62, boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor=SURFACE, edgecolor=GRID, linewidth=1.2))
    ax.text(6.0, 0.41, "Fair evaluation: greedy player on fixed Easy, Medium and Hard, held-out seeds",
            ha="center", va="center", fontsize=9.5, color=TEXT)
    arrow(ax, (1.4, 1.5), (2.2, 0.45), "", TEXT_2, rad=0.25)
    ax.text(0.95, 0.75, "checkpoints", ha="center", fontsize=9, color=TEXT_2)
    ax.text(5.0, 4.4, "Two learners: the controller picks the difficulty the player trains on",
            ha="center", va="top", fontsize=13, color=TEXT, fontweight="bold")
    ax.text(5.0, 3.95, "Reward for the controller: +1 if the player's 5-episode mean is in the target band "
            "[2, 8] pipes, + progress, − 0.1 per switch", ha="center", va="top", fontsize=9.5, color=TEXT_2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"system.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def system_figure_vertical(out: Path):
    """Column-shaped version of the system diagram (for the poster)."""
    fig, ax = plt.subplots(figsize=(6.4, 5.85), constrained_layout=True)
    ax.set_xlim(0, 6.4)
    ax.set_ylim(0, 5.85)
    ax.axis("off")
    hard, medium = LEVEL_COLORS["hard"], LEVEL_COLORS["medium"]

    def vbox(y, title, body, color):
        ax.add_patch(FancyBboxPatch((0.9, y), 3.4, 1.15, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor="white", edgecolor=color, linewidth=2.4, zorder=2))
        ax.text(2.6, y + 0.88, title, ha="center", va="center", fontsize=12.5, fontweight="bold", color=TEXT)
        ax.text(2.6, y + 0.4, body, ha="center", va="center", fontsize=9.5, color=TEXT_2, linespacing=1.35)

    vbox(4.65, "Player: deep Q-network", "7 features → 128 → 64 → 2\nflap or not, every 2 frames", ACCENT)
    vbox(2.45, "Game", "Flappy Bird-style, fixed physics\nlevel = (pipe gap, pipe spacing)", medium)
    vbox(0.25, "Difficulty controller", "Q-learning, 27 states\n→ Easy / Medium / Hard", hard)

    def varrow(x, y0, y1, color):
        ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=16, color=color, lw=2))

    varrow(1.6, 4.6, 3.65, ACCENT)
    varrow(3.6, 3.65, 4.6, ACCENT)
    ax.text(1.5, 4.12, "action", ha="right", va="center", fontsize=10, color=TEXT)
    ax.text(3.7, 4.12, "state,\nreward", ha="left", va="center", fontsize=10, color=TEXT)
    varrow(1.6, 2.4, 1.45, hard)
    varrow(3.6, 1.45, 2.4, hard)
    ax.text(1.5, 1.92, "pipes cleared\nper episode", ha="right", va="center", fontsize=10, color=TEXT)
    ax.text(3.7, 1.92, "next level", ha="left", va="center", fontsize=10, color=TEXT)
    ax.text(5.2, 4.12, "inner loop:\nevery frame", ha="center", va="center", fontsize=10.5, color=ACCENT,
            fontweight="bold")
    ax.text(5.2, 1.92, "outer loop:\nevery 5\nepisodes", ha="center", va="center", fontsize=10.5, color=hard,
            fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"system_vertical.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


MOVE_COLORS = {"easier": "#257de0", "stay": "#d9d9d9", "harder": "#ec4647"}  # diverging: cool, neutral, warm
DECISION_STATES = [("easy", "below"), ("easy", "inside"), ("easy", "above"), ("medium", "below"),
                   ("medium", "inside"), ("medium", "above"), ("hard", "below")]
PERF_LABEL = {"below": "too hard", "inside": "in band", "above": "too easy"}


def decisions_figure(out: Path, conditions: list[tuple[str, str]], low=2, high=8, window=5,
                     name: str = "decisions"):
    """Share of easier / stay / harder moves after each kind of window, per controller (all seeds pooled)."""
    tables = {}
    for label, pattern in conditions:
        runs = sorted(glob.glob(pattern))
        tables[label] = (pd.concat([decision_table(load_windows(d, window, low, high)) for d in runs]), len(runs))
    fig, axes = plt.subplots(1, len(conditions), figsize=(4.1 * len(conditions) * FIG_SCALE, 3.6 * FIG_SCALE + 0.8 * (1 - FIG_SCALE)), sharey=True,
                             constrained_layout=True)
    ylabels = [f"{lvl.capitalize()}: {PERF_LABEL[perf]}" for lvl, perf in DECISION_STATES]
    y = np.arange(len(DECISION_STATES))[::-1]
    for ax, (label, (df, n_runs)) in zip(axes, tables.items()):
        for yi, (lvl, perf) in zip(y, DECISION_STATES):
            sub = df[(df.level == lvl) & (df.perf == perf)]
            left = 0.0
            for move in ("easier", "stay", "harder"):
                share = float((sub.move == move).mean()) if len(sub) else 0.0
                if share > 0:
                    ax.barh(yi, share, left=left, color=MOVE_COLORS[move], height=0.72, edgecolor="white",
                            linewidth=2)
                    if share >= 0.12:
                        ax.text(left + share / 2, yi, f"{share:.0%}", ha="center", va="center", fontsize=8,
                                color="white" if move != "stay" else TEXT)
                left += share
            ax.text(1.02, yi, f"n={len(sub)}", va="center", fontsize=7.5, color=TEXT_2)
        title = label if FIG_SCALE >= 1 else label.replace("Q-learning, no switch penalty", "Q, no switch penalty")
        ax.set_title(f"{title} ({n_runs} runs)", loc="left", fontsize=11, color=TEXT)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.tick_params(colors=TEXT_2, labelsize=8.5, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_yticks(y, ylabels, fontsize=9, color=TEXT)
    handles = [Rectangle((0, 0), 1, 1, color=MOVE_COLORS[m]) for m in ("easier", "stay", "harder")]
    names = ["next level easier", "stay", "next level harder"]
    if FIG_SCALE >= 1:
        fig.legend(handles, names, loc="outside upper right", ncol=3, frameon=False, fontsize=9)
        fig.suptitle("What each controller did after each kind of 5-episode window (band [2, 8] pipes)",
                     fontsize=11, color=TEXT, x=0.01, ha="left")
    else:
        fig.legend(handles, names, loc="outside lower center", ncol=3, frameon=False, fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    ap.add_argument("--fig-scale", type=float, default=1.0, help="shrink data figures, keeping font sizes")
    args = ap.parse_args()
    global FIG_SCALE
    FIG_SCALE = args.fig_scale
    args.out.mkdir(parents=True, exist_ok=True)
    presets_figure(args.out)
    system_figure(args.out)
    system_figure_vertical(args.out)
    decisions_figure(args.out, [("Rule-based", "results/phase4/p4_rule_s[0-4]_*"),
                                ("Q-learning", "results/phase4/p4_qlearn_s[0-4]_*"),
                                ("Q-learning, no switch penalty", "results/phase4_ablation/p4abl_*")])
    if FIG_SCALE < 1:  # poster: rule vs Q-learning only, so the text stays large
        decisions_figure(args.out, [("Rule-based", "results/phase4/p4_rule_s[0-4]_*"),
                                    ("Q-learning", "results/phase4/p4_qlearn_s[0-4]_*")], name="decisions_2")
    print(f"wrote {args.out}/presets, system, decisions (.png and .pdf)")


if __name__ == "__main__":
    main()
