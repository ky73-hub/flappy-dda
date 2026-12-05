# flappy-dda

COMP 576 (Fall 2026) project: **Learning-Based Dynamic Difficulty Adjustment for Deep Reinforcement Learning Game Agents.**

A DQN learns to play a Flappy Bird-style game while a separate tabular Q-learning controller picks
Easy / Medium / Hard pipe spacing between episodes based on the player's recent performance.
The learned controller is compared against fixed Medium difficulty and a rule-based threshold policy.

See [docs/proposal.md](docs/proposal.md) for the full proposal.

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
```

## Plan

1. **Game and observations** - mechanics, state features, seeded replay, three playable presets.
2. **Deep RL player** - DQN at fixed Medium; beat a random-action baseline; save checkpoints and episode logs.
3. **Adaptive policies** - rule-based baseline and tabular Q-learning controller; difficulty changes only between episodes.
4. **Comparative evaluation** - matched budgets, >=3 seeds, greedy evaluation on fixed Easy/Medium/Hard, learning curves.

Primary metrics: mean pipes cleared per evaluation episode and the fraction of episodes reaching a fixed
pipe-count threshold. Survival time is not used as a headline metric, since closer spacing means more
pipes per unit time.
