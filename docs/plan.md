# Project Plan (working document)

High-level roadmap for the COMP 576 DDA project. Each phase is described by its **goal**, **outputs**,
**exit criteria**, and **open questions**. Concrete design (APIs, numbers, file names) is decided at the
start of each phase, not here. Update this file as decisions are made.

Parent work: [KishanYern/Personal-Game-Designer](https://github.com/KishanYern/Personal-Game-Designer)
(branch `master`). It has a pygame Flappy Bird env with a headless mode and a Double-DQN player. Its planned
PPO level generator was never built. This project replaces that idea with a tabular Q-learning difficulty
controller and a controlled three-way comparison.

---

## Guiding principles (apply to every phase)

- **One variable changes.** Difficulty affects only the vertical gap and the horizontal pipe spacing.
  Physics, speeds, rewards, and the player architecture stay the same in every condition.
- **Fair budgets.** Measure training cost in environment steps (or a similar interaction count), not
  episodes, because Easy episodes run longer than Hard ones.
- **Common evaluation.** Judge the player only by greedy play on fixed Easy, Medium, and Hard settings with
  preselected seeds. Never judge it by what it saw during training.
- **Fair metrics.** Use pipes cleared and the rate of reaching a pipe threshold. Survival time is
  secondary, because closer spacing means more pipes per second.
- **Reproducibility.** Every run is set by a config and a seed, logs to its own results directory, and can
  be re-run exactly.
- **Interpretability.** The difficulty controller stays small enough that its Q-table and choices can be
  read and plotted.
- **Honest outcome.** A null or negative result is acceptable. The goal is clear evidence either way.

---

## Phase 0: Foundation and porting

**Goal:** Get a clean, testable starting point from the parent repo inside this package layout.

- Decide what to port from the parent env and DQN agent and what to rewrite.
- Fix parent quirks that would bias the study:
  - the scoring window depends on scroll speed;
  - the reward constants in the code don't match its README;
  - spawn timing is counted in frames rather than horizontal distance;
  - `step()` doesn't follow the standard env interface.
- Set up config loading, seeding, a logging convention, and test scaffolding.

**Exit:** The env runs headless, tests run, and a config-plus-seed run produces a log.
**Open:** Whether to follow the Gymnasium API or keep a thin custom interface. Whether rendering is in scope
beyond debugging and demos.

## Phase 1: Game and observations

**Goal:** A correct, seeded game whose difficulty is set only by (gap, spacing).

- Difficulty is a setting passed in at reset, so it can't change mid-episode.
- Deterministic pipe generation from a seed, so evaluation episodes are identical across runs.
- Normalized state features: bird height, velocity, next-pipe distance, and next gap position. Decide
  whether to add information about the pipe after next, since Hard spacing may need it.
- Tests: collisions, pipe counting, determinism, and checks that presets change only the intended
  parameters.
- Playability check for each preset, using a scripted or heuristic agent and/or manual play. Choose preset
  values so the levels are clearly separated but all can be won.

**Exit:** Preset values are filled in [configs/presets.yaml](../configs/presets.yaml) with evidence that each
is playable and that they differ in difficulty.
**Open:** How to quantify "well separated", for example the score gap of a heuristic agent across presets.

## Phase 2: DQN player (fixed Medium)

**Goal:** A DQN player that reliably learns at Medium and clearly beats a random-action baseline.

- Training loop with replay, a target network, and an exploration schedule. Port and tidy the parent's
  Double-DQN.
- Episode-level logging schema: pipes, steps, collision type, difficulty, and controller decision slots
  for later.
- Checkpointing at regular step intervals.
- **Build the evaluation harness here.** Greedy play on fixed Easy/Medium/Hard with fixed seeds,
  run on checkpoints. Every later phase reuses it.
- Pilot runs to settle the hyperparameters and reward shaping, and to pick a total step budget that is
  long enough to see learning but leaves room for a curriculum to help.

**Exit:** Across a few seeds, the Medium learning curves rise well above the random baseline. The budget
and hyperparameters are frozen for all later conditions.
**Open:** Reward shaping (per-pipe reward against survival bonus). Whether evaluation episodes need a pipe
cap so a strong player's episodes stay bounded.

## Phase 3: Difficulty controllers

**Goal:** Three interchangeable controllers behind one interface. Each looks at recent player performance
and picks the next episode's difficulty.

- Controller interface: observe episode results, then choose a difficulty for the next episode or window.
  Calls happen only between episodes.
- **Fixed Medium:** the control condition.
- **Rule-based:** move difficulty up or down when performance crosses thresholds.
- **Tabular Q-learning:**
  - coarse discrete state: a recent-performance bucket, its trend, and possibly the current level;
  - actions: Easy, Medium, Hard;
  - reward: favor a calibrated challenge range and sustained improvement, with a small penalty for
    switching. It must not reward always picking Easy.
- Pilot runs to choose the target performance range, the decision granularity (per episode or per window),
  and the controller's learning and exploration rates.
- Tests: difficulty changes only between episodes, and the Q-table updates.

**Exit:** Both adaptive controllers run end to end with the player. The Q-controller's behavior is
non-trivial and readable from logs, meaning it doesn't collapse to one level for no reason.
**Open:** Exact state discretization and reward formula. Whether the controller learns fresh in each run
(online alongside the player) or carries over between runs. The proposal implies online. The player keeps
changing, so the controller is solving a moving problem; that is a known limitation.

## Phase 4: Comparative experiments

**Goal:** A matched-budget comparison of Fixed, Rule-based, and Q-learning conditions.

- Same player architecture, hyperparameters, step budget, and evaluation procedure for every condition.
- At least 3 seeds per condition, more if compute allows.
- Evaluate every saved checkpoint on the common Easy/Medium/Hard settings.
- Gather controller diagnostics: how often each level is chosen, how often it switches, and difficulty
  over time.

**Exit:** All runs are complete and the evaluation results are aggregated into tidy tables.
**Open:** Seed count against compute. The statistical approach (confidence intervals over seeds, a simple
significance test, or descriptive comparison only). Whether one small ablation fits, such as a
Q-controller without the switching penalty.

## Phase 5: Analysis and report

**Goal:** Turn the results into evidence and a write-up.

- Learning curves (evaluation pipes against steps) per condition, with spread across seeds.
- Steps needed to reach a set performance level. Final performance on each evaluation preset. Threshold
  success rates.
- Controller behavior plots: difficulty over training, and the learned Q-table or policy.
- Discussion of whether learned adaptation helps, hurts, or makes no difference. Compare it with the
  rule-based baseline. State the limitations: the two spacing parameters are coupled, the study uses one
  game, and the player is an AI rather than a human.

**Exit:** Final report and figures, with plots that can be regenerated from scripts in `scripts/`.

---

## Cross-phase risks

| Risk | Where it bites | Mitigation |
|------|----------------|------------|
| Unstable DQN training | 2–4 | Pilot tuning, multiple seeds, freeze hyperparameters before Phase 4 |
| Presets not well separated, or Hard unplayable | 1, 4 | Heuristic or scripted playability checks before any RL |
| Sparse or noisy feedback for the controller | 3 | Windowed performance summaries, coarse states, pilot reward checks |
| Controller exploits Easy | 3 | Reward a challenge band rather than raw survival; common-setting evaluation |
| Unequal budgets across conditions | 4 | Count budgets in environment steps |
| Compute limits | 4 | Small MLP, headless env, cap seeds and checkpoint frequency |

## Decision log

Record each phase's concrete design decisions here as they are made.

- *(empty)*
