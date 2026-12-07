"""Compare training runs: summary table and learning curves from each run's evals.csv.

Runs are grouped by name (the run directory minus its "_s<seed>_<timestamp>" suffix), so
seeds of the same variant are aggregated.

    python scripts/compare_runs.py results/pilots --out results/pilots/curves.png
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Reference categorical palette (fixed order, light mode) from the dataviz guidelines.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
PRESETS = ["easy", "medium", "hard"]
RUN_RE = re.compile(r"^(?P<name>.+)_s(?P<seed>\d+)_\d{8}-\d{6}(?:_\d+)?$")


def load_runs(roots: list[Path]) -> pd.DataFrame:
    frames = []
    for root in roots:
        for evals in sorted(root.glob("**/evals.csv")):
            m = RUN_RE.match(evals.parent.name)
            if not m:
                continue
            df = pd.read_csv(evals)
            df["variant"], df["seed"] = m["name"], int(m["seed"])
            frames.append(df)
    if not frames:
        raise SystemExit(f"No runs with evals.csv under {roots}")
    return pd.concat(frames, ignore_index=True)


def summary_table(df: pd.DataFrame, last_k: int = 5, at_step: int | None = None) -> pd.DataFrame:
    """Per variant: mean over its last ``last_k`` evaluations (per seed, then mean ± sd across seeds)
    and the best single evaluation. ``at_step`` truncates runs first, to compare equal budgets."""
    if at_step is not None:
        df = df[df.step <= at_step]
    rows = []
    for variant, g in df.groupby("variant", sort=False):
        row = {"variant": variant, "seeds": g.seed.nunique(), "max_step": int(g.step.max())}
        for p in PRESETS:
            col = f"{p}_mean_pipes"
            per_seed_last = g.sort_values("step").groupby("seed")[col].apply(lambda x: x.tail(last_k).mean())
            row[f"{p}_last{last_k}"] = f"{per_seed_last.mean():.1f} ± {per_seed_last.std(ddof=0):.1f}"
            row[f"{p}_best"] = round(g.groupby("seed")[col].max().mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("variant")


def plot(df: pd.DataFrame, out: Path, title: str):
    variants = list(dict.fromkeys(df.variant))
    if len(variants) > len(SERIES):
        raise SystemExit("Too many variants for one chart; filter or facet them")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, constrained_layout=True)
    for ax, preset in zip(axes, PRESETS):
        col = f"{preset}_mean_pipes"
        for color, variant in zip(SERIES, variants):
            g = df[df.variant == variant].groupby("step")[col]
            mean, lo, hi = g.mean(), g.min(), g.max()
            ax.fill_between(mean.index, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(mean.index, mean.values, color=color, linewidth=2, label=variant)
        ax.set_title(f"Evaluated on {preset.capitalize()}", color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("environment steps", color=TEXT_2)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_2)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    axes[0].set_ylabel("mean pipes per greedy episode", color=TEXT_2)
    axes[0].set_ylim(bottom=0)
    axes[-1].legend(frameon=False, loc="upper left", fontsize=9, labelcolor=TEXT)
    fig.suptitle(f"{title}  (line = mean over seeds, band = min to max)", color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.savefig(out, dpi=130, facecolor="white")
    print(f"plot: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="PNG path for learning curves")
    ap.add_argument("--title", default="Greedy evaluation during training")
    ap.add_argument("--last-k", type=int, default=5, help="summarise each run by its last k evaluations")
    ap.add_argument("--at-step", type=int, default=None, help="only use evaluations up to this step")
    args = ap.parse_args()

    df = load_runs(args.roots)
    pd.set_option("display.width", 220)
    print(summary_table(df, args.last_k, args.at_step).to_string())
    if args.out:
        plot(df, args.out, args.title)


if __name__ == "__main__":
    main()
