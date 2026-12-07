"""Phase 4 comparison: per-condition tables with 95% CIs, tests against a reference, and figures.

Per run (one seed of one condition) it computes:
  - last-k: mean of the last k in-training evaluations (10 seeds each) per preset
  - auc: mean of all in-training evaluations on a preset (normalised area under the learning curve)
  - reeval: mean pipes and success rate over reeval.csv (last checkpoints x held-out seeds), if present
  - controller diagnostics: share of training frames per level, switches

Across seeds: mean, sd, 95% t-interval. Against the reference condition: difference of means and a
two-sided exact permutation p-value (all C(n1+n2, n1) relabelings), which needs no normality assumption.

    python scripts/phase4_report.py results/phase4 --out results/phase4/report
"""

from __future__ import annotations

import argparse
import itertools
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PRESETS = ["easy", "medium", "hard"]
LEVELS = PRESETS
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FIG_SCALE = 1.0  # < 1 shrinks figures while keeping font sizes (for the poster)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
RUN_RE = re.compile(r"^(?P<name>.+)_s(?P<seed>\d+)_\d{8}-\d{6}(?:_\d+)?$")
# Two-sided 95% critical values of Student's t for df = 1..30 (scipy is not a dependency).
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
       2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
       2.045, 2.042]


def t95(df: int) -> float:
    return T95[df - 1] if df <= len(T95) else 1.96


def ci95(x: np.ndarray) -> tuple[float, float, float]:
    """Mean and half-width of the 95% t-interval (half-width nan for n < 2)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), float(np.std(x)), float("nan")
    sd = x.std(ddof=1)
    return float(x.mean()), float(sd), t95(len(x) - 1) * sd / math.sqrt(len(x))


def permutation_p(a: np.ndarray, b: np.ndarray, max_exact: int = 200_000, rng_seed: int = 0) -> float:
    """Two-sided p-value for a difference in means; exact when the relabelings are few enough."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled, n = np.concatenate([a, b]), len(a)
    observed = abs(a.mean() - b.mean())
    total = pooled.sum()
    if math.comb(len(pooled), n) <= max_exact:
        idx = itertools.combinations(range(len(pooled)), n)
        diffs = [abs(pooled[list(c)].sum() / n - (total - pooled[list(c)].sum()) / len(b)) for c in idx]
    else:
        rng = np.random.default_rng(rng_seed)
        diffs = []
        for _ in range(max_exact):
            s = rng.permutation(len(pooled))[:n]
            diffs.append(abs(pooled[s].sum() / n - (total - pooled[s].sum()) / len(b)))
    return float(np.mean(np.asarray(diffs) >= observed - 1e-12))


def frames_to_reach(ev: pd.DataFrame, col: str, threshold: float, smooth: int) -> float:
    """First evaluation step at which the run's rolling-mean score reaches ``threshold`` (nan if never)."""
    rolled = ev[col].rolling(smooth, min_periods=smooth).mean()
    hit = ev.step[rolled >= threshold]
    return float(hit.iloc[0]) if len(hit) else float("nan")


def per_run_metrics(roots: list[Path], last_k: int, success_threshold: int, reach: float = 10.0,
                    smooth: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs, curves = [], []
    for root in roots:
        for evals_file in sorted(root.glob("**/evals.csv")):
            run_dir = evals_file.parent
            m = RUN_RE.match(run_dir.name)
            if not m or not (run_dir / "final.pt").exists():
                continue
            ev = pd.read_csv(evals_file).sort_values("step")
            row = {"condition": m["name"], "seed": int(m["seed"])}
            for p in PRESETS:
                row[f"{p}_last{last_k}"] = ev[f"{p}_mean_pipes"].tail(last_k).mean()
                row[f"{p}_auc"] = ev[f"{p}_mean_pipes"].mean()
            row["frames_to_medium_reach"] = frames_to_reach(ev, "medium_mean_pipes", reach, smooth)
            re_file = run_dir / "reeval.csv"
            if re_file.exists():
                rv = pd.read_csv(re_file)
                for p in PRESETS:
                    pipes = rv.loc[rv.preset == p, "pipes"]
                    row[f"{p}_reeval"] = pipes.mean()
                    row[f"{p}_reeval_success"] = (pipes >= success_threshold).mean()
            eps = pd.read_csv(run_dir / "episodes.csv")
            frames = eps.groupby("difficulty").steps.sum().reindex(LEVELS, fill_value=0)
            for lvl in LEVELS:
                row[f"frames_{lvl}"] = frames[lvl] / frames.sum()
            row["switches"] = int(eps.ctrl_switches.iloc[-1]) if "ctrl_switches" in eps else 0
            row["train_episodes"] = len(eps)
            runs.append(row)
            curves.append(ev.assign(condition=m["name"], seed=int(m["seed"])))
    if not runs:
        raise SystemExit(f"No finished runs under {roots}")
    return pd.DataFrame(runs), pd.concat(curves, ignore_index=True)


def summary(runs: pd.DataFrame, metrics: list[str], reference: str | None) -> pd.DataFrame:
    rows = []
    ref = runs[runs.condition == reference] if reference else None
    for cond, g in runs.groupby("condition", sort=False, observed=True):
        for metric in metrics:
            vals = g[metric].dropna().values if metric in g else []
            if len(vals) == 0:
                continue
            mean, sd, half = ci95(vals)
            row = {"condition": cond, "metric": metric, "n": len(vals), "mean": mean, "sd": sd,
                   "ci_lo": mean - half, "ci_hi": mean + half}
            ref_vals = ref[metric].dropna().values if ref is not None and metric in ref else []
            if cond != reference and len(ref_vals) > 0:
                row["diff_vs_ref"] = mean - ref_vals.mean()
                row["p_perm"] = permutation_p(vals, ref_vals)
            rows.append(row)
    return pd.DataFrame(rows)


DISPLAY = {"fixed": "Fixed\nMedium", "rule": "Rule-based", "qlearn": "Q-learning",
           "qlearn_nopenalty": "Q, no switch\npenalty", "hard": "Fixed\nHard",
           "qlearn_v2": "Q-learning v2\n(graded reward)", "lp": "Learning\nprogress", "random": "Random\nlevel",
           "target": "Target\nprogress"}


SHORT = {"fixed": "Fixed", "rule": "Rule", "qlearn": "Q-learn", "qlearn_nopenalty": "Q, no\npenalty", "hard": "Hard",
         "qlearn_v2": "Q v2", "lp": "LP", "random": "Random", "target": "Target"}


def label(cond: str) -> str:
    short = re.sub(r"^p\d+(abl)?_", "", cond)
    return (DISPLAY if FIG_SCALE >= 1 else SHORT).get(short, short)


def style(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def plot_curves(curves: pd.DataFrame, conditions: list[str], out: Path, smooth: int = 1):
    cols = [f"{p}_mean_pipes" for p in PRESETS]
    curves = curves.sort_values("step").copy()
    if smooth > 1:  # rolling mean within each run, before averaging across runs
        curves[cols] = curves.groupby(["condition", "seed"], observed=True)[cols].transform(
            lambda x: x.rolling(smooth, min_periods=1).mean())
    fig, axes = plt.subplots(1, 3, figsize=(13 * FIG_SCALE, 3.8 * FIG_SCALE + 0.9 * (1 - FIG_SCALE)), constrained_layout=True)
    for ax, preset in zip(axes, PRESETS):
        col = f"{preset}_mean_pipes"
        for color, cond in zip(SERIES, conditions):
            g = curves[curves.condition == cond].groupby("step")[col]
            mean, n, sd = g.mean(), g.count(), g.std(ddof=1).fillna(0)
            half = np.array([t95(k - 1) if k > 1 else 0 for k in n]) * sd / np.sqrt(n)
            ax.fill_between(mean.index, np.maximum(mean - half, 0), mean + half, color=color, alpha=0.15, linewidth=0)
            ax.plot(mean.index, mean.values, color=color, linewidth=2, label=label(cond).replace("\n", " "))
        ax.set_title(f"Evaluated on {preset.capitalize()}", color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("training frames", color=TEXT_2)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        style(ax)
    axes[0].set_ylabel("mean pipes cleared (10 seeds)", color=TEXT_2)
    handles, labels = axes[0].get_legend_handles_labels()
    if FIG_SCALE >= 1:
        fig.legend(handles, labels, loc="outside upper right", ncol=len(conditions), frameon=False, fontsize=9)
        fig.suptitle("Greedy evaluation during training (mean over runs, 95% CI band"
                     + (f", rolling mean of {smooth} evals per run)" if smooth > 1 else ")"), color=TEXT, fontsize=12,
                     x=0.01, ha="left")
    else:
        fig.legend(handles, labels, loc="outside lower center", ncol=len(conditions), frameon=False, fontsize=10)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")


def plot_final(runs: pd.DataFrame, conditions: list[str], metric_suffix: str, ylabel: str, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12 * FIG_SCALE, 3.8 * FIG_SCALE + 0.9 * (1 - FIG_SCALE)), constrained_layout=True)
    rng = np.random.default_rng(0)
    for ax, preset in zip(axes, PRESETS):
        col = f"{preset}_{metric_suffix}"
        for i, (color, cond) in enumerate(zip(SERIES, conditions)):
            vals = runs.loc[runs.condition == cond, col].values
            jitter = rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(i + jitter, vals, s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3)
            mean, _, half = ci95(vals)
            ax.errorbar(i + 0.3, mean, yerr=half if np.isfinite(half) else None, fmt="o", color=TEXT,
                        markersize=5, capsize=3, linewidth=1.2, zorder=4)
        ax.set_xticks(range(len(conditions)), [label(c) for c in conditions], fontsize=9)
        ax.set_xlim(-0.5, len(conditions) - 0.3)
        ax.set_ylim(bottom=0)
        ax.set_title(f"{preset.capitalize()}", color=TEXT, fontsize=11, loc="left")
        style(ax)
    axes[0].set_ylabel(ylabel, color=TEXT_2)
    if FIG_SCALE >= 1:
        fig.suptitle("Final performance per seed (dots) with mean and 95% CI (black)", color=TEXT, fontsize=12,
                     x=0.01, ha="left")
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="output directory for tables and figures")
    ap.add_argument("--reference", default=None, help="condition to test against (default: name containing 'fixed')")
    ap.add_argument("--order", nargs="*", default=None, help="condition order for tables and colors")
    ap.add_argument("--last-k", type=int, default=5)
    ap.add_argument("--smooth", type=int, default=4, help="rolling window (evals) for the curves figure")
    ap.add_argument("--fig-scale", type=float, default=1.0, help="shrink figures, keeping font sizes")
    ap.add_argument("--figures-only", action="store_true", help="write figures only (no tables)")
    ap.add_argument("--success-threshold", type=int, default=20)
    ap.add_argument("--reach", type=float, default=10.0,
                    help="Medium score (rolling mean of --smooth evals) for the frames-to-reach metric")
    args = ap.parse_args()

    global FIG_SCALE
    FIG_SCALE = args.fig_scale
    runs, curves = per_run_metrics(args.roots, args.last_k, args.success_threshold, args.reach, args.smooth)
    conditions = args.order or sorted(runs.condition.unique(), key=lambda c: ("fixed" not in c, "rule" not in c, c))
    runs["condition"] = pd.Categorical(runs.condition, conditions, ordered=True)
    runs = runs.sort_values(["condition", "seed"])
    reference = args.reference or next((c for c in conditions if "fixed" in c), None)

    metrics = [f"{p}_{s}" for s in ("reeval", "reeval_success", f"last{args.last_k}", "auc") for p in PRESETS]
    metrics += ["frames_to_medium_reach"] + [f"frames_{lvl}" for lvl in LEVELS] + ["switches", "train_episodes"]
    table = summary(runs, metrics, reference)

    args.out.mkdir(parents=True, exist_ok=True)
    if not args.figures_only:
        runs.to_csv(args.out / "per_run.csv", index=False)
        table.to_csv(args.out / "summary.csv", index=False)

    pd.set_option("display.width", 200)
    fmt = table.copy()
    fmt["mean ± 95% CI"] = [f"{m:.2f} [{lo:.2f}, {hi:.2f}]" for m, lo, hi in zip(fmt["mean"], fmt.ci_lo, fmt.ci_hi)]
    cols = ["condition", "metric", "n", "mean ± 95% CI"] + [c for c in ("diff_vs_ref", "p_perm") if c in fmt]
    if not args.figures_only:
        print(f"reference: {reference}\n")
        print(fmt[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    plot_curves(curves, conditions, args.out / "curves.png", args.smooth)
    has_reeval = "medium_reeval" in runs
    plot_final(runs, conditions, "reeval" if has_reeval else f"last{args.last_k}",
               "mean pipes, held-out seeds" if has_reeval else f"mean of last {args.last_k} evals",
               args.out / "final.png")
    print(f"\nwrote {args.out}/" + ("" if args.figures_only else "per_run.csv, summary.csv, ") + "curves.png, final.png")


if __name__ == "__main__":
    main()
