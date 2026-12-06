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

## Phase 0: Foundation and porting *(done on branch `phase-0`, see decision log)*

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

## Phase 1: Game and observations *(done on branch `phase-1`, see decision log)*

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

### Phase 0 (2026-12-05, branch `phase-0`)

**Repo.** We started fresh in this repo instead of forking. GitHub won't fork a repo into the account that
owns it, and the parent's layout doesn't match. The parent is credited in the README and in module
docstrings. Its pygame sprites and sounds were not ported, because they copy the original game's art. Rendering
uses plain shapes and is for debugging and manual playtests only.

**Environment** ([flappy_env.py](../src/flappy_dda/env/flappy_env.py)):
- Gymnasium API. `step` returns `(obs, reward, terminated, truncated, info)`, and `max_steps` is an
  optional truncation.
- Rewritten in plain float physics, with no pygame `Rect` and no `int()` truncation of motion. pygame loads
  only when rendering.
- Kept the parent's physics constants: gravity 0.25, flap -12, pipe speed 5, pipe width 104, bird hitbox
  68x48, bird x = 100, floor at 900.
- Changed from the parent:
  - The ceiling is the screen top (0); the parent allowed -100.
  - The bird starts at y = 450, mid-playfield; the parent used 512.
  - Gap centres are drawn uniformly from [250, 650]; the parent used {250, 450, 650}.
- Difficulty is `DifficultyParams(pipe_gap, pipe_spacing)`, set only through
  `reset(options={"difficulty": ...})`, and it stays fixed until the next such reset. Spacing is the
  horizontal distance in px between pipe centres. The parent's default works out to 300 px gap and 720 px
  spacing.
- A pipe is "cleared" when its right edge is behind the bird's left edge. This replaces the parent's
  95–105 px window, which depended on pipe speed.
- One RNG draw per pipe, so a given seed gives the same gap-centre sequence under every difficulty.
- Two uncleared pipes are always generated ahead of the bird. The observation therefore describes the real
  next pipe even while it is off-screen; the parent substituted default values.
- Observation: the parent's 4 features (y, velocity, next-pipe dx, next gap centre), normalised to the
  playfield.
- Rewards are configurable. Defaults are the parent's code values (+0.1 survive, +1 pipe, -1 pipe hit,
  -5 floor/ceiling hit); its README listed different ones.

**DQN** ([dqn.py](../src/flappy_dda/player/dqn.py)):
- Kept the parent's 128-64 MLP, Adam at 1e-4, gamma 0.99, Double-DQN, Huber loss, gradient clipping at
  1.0, and 50k buffer with batch size 64.
- Epsilon decay and target syncs now count environment steps. The placeholders are 100k decay steps and a
  1k-step sync interval, to be tuned in Phase 2.
- The bootstrap mask uses `terminated` only. Randomness comes from seeded generators, the replay buffer is
  a NumPy ring buffer, and the device is CPU.

**Infrastructure:**
- [configs/default.yaml](../configs/default.yaml) holds the config.
- `make_run_dir` writes a config snapshot and meta (seed, git commit); `EpisodeLogger` writes one CSV row
  per episode.
- [scripts/run_episodes.py](../scripts/run_episodes.py) runs the baseline policies and
  [scripts/play.py](../scripts/play.py) is for manual play.
- 29 pytest tests: API compliance, collisions, exact pipe counting, determinism, difficulty isolation,
  truncation, replay buffer, epsilon schedule, terminal masking, and checkpoint round-trip.

**Reference player.** `lookahead_action` is a search-based scripted player. With a horizon of 96 frames and
a decision every 6 frames, it cleared 50 of 50 pipes on all 10 pilot seeds at the parent's default
difficulty.

### Phase 1 (2026-12-06, branch `phase-1`)

**Feasibility oracle** ([oracle.py](../src/flappy_dda/env/oracle.py)). For a given seed it tracks every
reachable bird state frame by frame, merging states within 1–2 px, and returns how many pipes any action
sequence could clear. It also reports the mean size of the reachable set, used as a "room for error"
measure. The Phase 0 lookahead planner is kept for tests, but it isn't a good difficulty ruler: its scores
are non-monotonic in spacing because of its fixed search horizon.

**Sweep** ([sweep_presets.py](../scripts/sweep_presets.py)): gap 240–400 × spacing 400–800, 10 seeds,
50 pipes.
- Every spacing ≥ 500 px was winnable on all seeds, down to a 240 px gap.
- Below that, pipe sequences become impossible. A 450 px spacing needs a gap ≥ 280 px and a 400 px spacing
  needs ≥ 320 px. The cause: consecutive gap centres can differ by up to 400 px, and close pipes leave no
  time to climb or drop that far.
- A noisy-player proxy, which flips the planner's action with probability p each frame, hit the floor at
  1–3 pipes even at p = 0.005, because one accidental flap rises almost a full gap. It is not used.

**Presets** ([presets.yaml](../configs/presets.yaml)), chosen by the user from three oracle-checked options:

| Level  | Gap | Spacing | Winnable (100 pipes, 30 seeds) | Room for error |
|--------|-----|---------|--------------------------------|----------------|
| Easy   | 400 | 850     | 30/30                          | 12.8k          |
| Medium | 300 | 720     | 30/30                          | 9.6k           |
| Hard   | 260 | 550     | 30/30                          | 6.5k           |

- Medium is the parent's default and the default difficulty in [default.yaml](../configs/default.yaml).
- Hard keeps 50 px of spacing above the tightest spacing that was always winnable at a 260 px gap.
- Reproduce with `python scripts/check_presets.py`.

**Observation**, chosen by the user: 7 relative + lookahead features.
- Bird y and velocity.
- dx to the next pipe.
- Room above and room below inside the next gap. These sum to (gap − bird height) / H, so the gap size is
  visible.
- dx to the pipe after next, and that pipe's gap centre relative to the bird.
- This exposed an ordering bug: the env refilled the pipe lookahead before marking pipes cleared. It now
  refills after clearing.

**Tests:** 39, now also covering the oracle, the preset ordering and isolation, and each observation feature
against the raw state.

**Still open, deferred to Phase 2.** "Well separated" is so far supported only by the oracle's
room-for-error ordering. The real test is a DQN trained at Medium and evaluated on all three presets. If
Medium turns out too hard for the DQN within budget, revisit the presets.

### Findings to carry forward

- **Phase 2, exploration.** A uniform random policy clears 0 pipes in 200 episodes because it hits the
  ceiling every time. A policy that flaps 5% of the time also cleared 0 pipes, in 10 episodes. "Beat
  random" is a trivial bar, and epsilon=1 exploration with 50/50 actions may never reach a pipe. Consider
  exploration that rarely flaps, or a better baseline.
- **Phase 2, compute.** CPU only: about 640 DQN training steps/s on one thread, and 8 threads is slower.
  Run seeds and conditions as parallel single-thread processes (8 cores). Updating every 4 steps instead of
  every step should give roughly 4× more throughput. The AMD GPU is not worth setting up for a 4→128→64→2
  MLP.
