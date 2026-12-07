# flappy-dda

COMP 576 (Fall 2026) project: **Learning-Based Dynamic Difficulty Adjustment for Deep Reinforcement Learning Game Agents.**

A DQN learns to play a Flappy Bird-style game while a separate tabular Q-learning controller picks
Easy / Medium / Hard (pipe gap and spacing) between episodes based on the player's recent performance.
The learned controller is compared against fixed Medium difficulty and a rule-based threshold policy, with
follow-up controllers and a "Very Hard" target that fixed training cannot learn.

**Deliverables:**
- [Poster (48×36 in PDF)](docs/poster/poster.pdf)
- [Paper, IEEE LaTeX source](docs/paper/main.tex) (compile on Overleaf; see [docs/paper/README.md](docs/paper/README.md))
- [Full report](docs/report.md)
- [Controller demo video](docs/demo/controller_demo.mp4)

See [docs/proposal.md](docs/proposal.md) for the full proposal and [docs/plan.md](docs/plan.md) for the
phase roadmap and decision log.

This project extends [Personal-Game-Designer](https://github.com/KishanYern/Personal-Game-Designer), which
had a pygame Flappy Bird-style environment and a Double-DQN player. The environment was rewritten (Gymnasium
API, pixel-based pipe spacing, seeded pipe generation, difficulty fixed per episode) and the DQN was ported
with step-based schedules. The parent's planned PPO level generator is replaced here by a tabular Q-learning
difficulty controller.

## Layout

```
src/flappy_dda/
  env/          game mechanics, state features, difficulty presets
  player/       DQN player (MLP, replay buffer, target network)
  difficulty/   fixed, rule-based, and Q-learning difficulty controllers
  evaluation/   common-setting evaluation and plots
configs/        presets and experiment configs
scripts/        training / evaluation entry points
tests/          mechanics, collision, and pipe-count tests
results/        checkpoints, logs, plots (git-ignored)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Scripts

```bash
python scripts/train.py --config configs/train_medium.yaml --seed 0     # DQN at fixed Medium (1M frames)
python scripts/train.py --config configs/train_rule.yaml --seed 0       # rule-based controller, band [2, 8]
python scripts/train.py --config configs/train_qlearn.yaml --seed 0     # Q-learning controller, band [2, 8]
python scripts/train.py --config configs/train_vh_rule.yaml --seed 0    # Very Hard ladder (also _fixed, _qlearn, _random)
python scripts/compare_runs.py results/<dir> --out curves.png           # summary table + learning curves
python scripts/controller_report.py results/<dir> --out levels.png --policy  # level shares, switches, Q-policy
python scripts/reevaluate.py results/<dir> --last-k 5 --seeds 100       # final checkpoints on held-out seeds
python scripts/phase4_report.py results/<dir> --out <dir>/report        # tables with 95% CIs, tests, figures
python scripts/eval_baselines.py                                        # random-action baselines on eval seeds
python scripts/run_episodes.py --policy random --episodes 100           # baseline policy, logs to results/
python scripts/run_episodes.py --policy lookahead --episodes 10 --max-pipes 50
python scripts/play.py --preset hard                                    # play it yourself (needs a display)
python scripts/check_presets.py                                         # oracle: presets winnable + room for error
python scripts/sweep_presets.py                                         # playability over a gap x spacing grid
python scripts/make_figures.py --out docs/figures --veryhard            # concept, decision and Very Hard figures
python scripts/make_poster.py --out docs/poster/poster.pdf              # the poster
```

Each run writes `results/<name>_<timestamp>/` with `config.yaml`, `meta.json` (seed, git commit, args), and
`episodes.csv` (one row per episode). Training runs add `evals.csv` (greedy evaluation on all presets every
25k frames), `checkpoints/`, `controller.jsonl`, and `final.pt`.

## Results

The write-up with all results and figures is in [docs/report.md](docs/report.md). The exact commands that
regenerate every number and figure are in its Appendix A, and the result tables are in
[docs/results/](docs/results/). The phase-by-phase design log is in [docs/plan.md](docs/plan.md).

- **Main comparison:** neither adaptive controller beat fixed Medium on Medium; both were far better on Easy.
  Q-learning did no better than the rule, and random levels matched both.
- **Very Hard follow-up (10 seeds):** on a 200 px gap that fixed training fails to learn, the rule's ladder
  raised the mean score from 7.5 to 11.6 pipes (p = 0.13), only in runs that reached the target; Q-learning and
  random levels gained nothing.

## Plan

1. **Game and observations** - mechanics, state features, seeded replay, three playable presets.
2. **Deep RL player** - DQN at fixed Medium; beat a random-action baseline; save checkpoints and episode logs.
3. **Adaptive policies** - rule-based baseline and tabular Q-learning controller; difficulty changes only between episodes.
4. **Comparative evaluation** - matched budgets, >=3 seeds, greedy evaluation on fixed Easy/Medium/Hard, learning curves.

Primary metrics: mean pipes cleared per evaluation episode and the fraction of episodes reaching a fixed
pipe-count threshold. Survival time is not used as a headline metric, since closer spacing means more
pipes per unit time.
