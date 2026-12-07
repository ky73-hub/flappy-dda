"""Difficulty-controller diagnostics for training runs.

For each run: share of training frames spent at each level, number of decisions and switches,
and (for Q-learning) the final greedy action in every visited state. Optionally plots, per
run, the share of frames at each level over training.

    python scripts/controller_report.py results/phase3 --out results/phase3/levels.png
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LEVELS = ["easy", "medium", "hard"]
# Ordinal one-hue ramp (light -> dark = easy -> hard) from the reference sequential blue.
LEVEL_COLORS = {"easy": "#84b9f3", "medium": "#257de0", "hard": "#0f4a96"}
TEXT, TEXT_2 = "#191919", "#666666"
RUN_RE = re.compile(r"^(?P<name>.+)_s(?P<seed>\d+)_\d{8}-\d{6}(?:_\d+)?$")


def runs(roots):
    for root in roots:
        for ep_file in sorted(Path(root).glob("**/episodes.csv")):
            m = RUN_RE.match(ep_file.parent.name)
            if m:
                yield m["name"], int(m["seed"]), ep_file.parent


def level_shares(df: pd.DataFrame, bin_frames: int) -> pd.DataFrame:
    df = df.assign(bin=(df.global_step // bin_frames) * bin_frames)
    shares = df.pivot_table(index="bin", columns="difficulty", values="steps", aggfunc="sum", fill_value=0)
    shares = shares.reindex(columns=LEVELS, fill_value=0)
    return shares.div(shares.sum(axis=1), axis=0)


def greedy_policy(state: dict) -> dict[str, str]:
    """Greedy action per visited (level, perf, trend) state, from the final Q-table."""
    q = np.array(state["q"])
    axes = state["axes"]
    out = {}
    for li, lvl in enumerate(axes["level"]):
        for pi, perf in enumerate(axes["perf"]):
            for ti, trend in enumerate(axes["trend"]):
                qs = q[li, pi, ti]
                if np.any(qs != 0):
                    out[f"{lvl}/{perf}/{trend}"] = axes["action"][int(np.argmax(qs))]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--bin", type=int, default=50_000, help="frames per bin for the level-share plot")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--policy", action="store_true", help="print the learned greedy policy of Q-learning runs")
    args = ap.parse_args()

    rows, plots = [], []
    for name, seed, run_dir in runs(args.roots):
        df = pd.read_csv(run_dir / "episodes.csv")
        frames = df.groupby("difficulty").steps.sum().reindex(LEVELS, fill_value=0)
        row = {"run": f"{name} s{seed}", "episodes": len(df)}
        row.update({f"{lvl}_frames": f"{frames[lvl] / frames.sum():.0%}" for lvl in LEVELS})
        if "ctrl_decisions" in df:
            row["decisions"], row["switches"] = int(df.ctrl_decisions.iloc[-1]), int(df.ctrl_switches.iloc[-1])
        last_quarter = df[df.global_step > df.global_step.max() * 0.75]
        row["last25%_level"] = last_quarter.difficulty.mode().iat[0]
        rows.append(row)
        plots.append((f"{name} s{seed}", level_shares(df, args.bin)))
        ctrl_file = run_dir / "controller.jsonl"
        if args.policy and ctrl_file.exists():
            last = json.loads(ctrl_file.read_text().strip().splitlines()[-1])
            if "q" in last:
                print(f"\n{name} s{seed} greedy policy (level/perf/trend -> action):")
                for k, v in greedy_policy(last).items():
                    print(f"  {k:<22} -> {v}")

    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).set_index("run").to_string())

    if args.out and plots:
        n = len(plots)
        cols = min(4, n)
        fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(3.6 * cols, 2.4 * np.ceil(n / cols)),
                                 sharex=True, sharey=True, squeeze=False, constrained_layout=True)
        for ax, (title, sh) in zip(axes.flat, plots):
            x = sh.index.values + args.bin / 2
            ax.stackplot(x, *[sh[lvl].values for lvl in LEVELS], colors=[LEVEL_COLORS[lvl] for lvl in LEVELS],
                         labels=[lvl.capitalize() for lvl in LEVELS], edgecolor="white", linewidth=1)
            ax.set_title(title, fontsize=9, color=TEXT, loc="left")
            ax.set_ylim(0, 1)
            ax.set_xlim(0, sh.index.max() + args.bin)
            ax.tick_params(colors=TEXT_2, labelsize=8)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            for side in ax.spines.values():
                side.set_visible(False)
        for ax in list(axes.flat)[n:]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper right", ncol=3, frameon=False, fontsize=9)
        fig.suptitle("Share of training frames at each difficulty level", color=TEXT, fontsize=11, x=0.01, ha="left")
        fig.savefig(args.out, dpi=130, facecolor="white")
        print(f"plot: {args.out}")


if __name__ == "__main__":
    main()
