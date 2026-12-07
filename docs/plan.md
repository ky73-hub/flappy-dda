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

## Phase 2: DQN player (fixed Medium) *(done on branch `phase-2`, see decision log)*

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

## Phase 3: Difficulty controllers *(done on branch `phase-3`, see decision log)*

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

## Phase 4: Comparative experiments *(done on branch `phase-4`, see decision log)*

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

## Phase 5: Analysis and report *(draft in [report.md](report.md))*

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

### Phase 2 (2026-12-06, branch `phase-2`)

**Infrastructure:**
- [training.py](../src/flappy_dda/training.py) runs one player under one difficulty controller for a fixed
  budget of environment steps. Every `eval_interval` steps it evaluates the greedy player and saves a
  checkpoint.
- [evaluate.py](../src/flappy_dda/evaluation/evaluate.py) runs greedy evaluation on all three presets
  with fixed seeds (900,000,000 + i, kept far from training-episode seeds), capped at 100 pipes per
  episode. Episodes run in lockstep with one batched network call per frame.
- `FixedController` provides the `select()` / `observe()` interface that Phase 3 controllers will
  implement.
- Configs support `base:` inheritance and `--set section.key=value` overrides.
- [compare_runs.py](../scripts/compare_runs.py) produces summary tables and learning curves.

**Throughput (i5-1135G7, 4 cores / 8 threads, 8 runs in parallel):** about 220 steps/s per run when
updating every step, and about 700 steps/s when updating every 4 steps.

**Pilot batch 1** (500k steps, 2 seeds, Medium training; mean pipes at the final checkpoint on
Easy / Medium / Hard):

| Variant | Easy | Medium | Hard |
|---|---|---|---|
| A: parent reward, 50% flap exploration | 0.5 | 0.8 | 0.1 |
| B: parent reward, 10% flap exploration | 0.1 | 0.2 | 1.8 |
| C: pipe reward (survive 0, pipe +1, any collision −1), 10% flap | **30.8 ± 8.9** | **12.1 ± 4.6** | 0.5 |
| D: parent reward, 10% flap, update every 4 steps | 1.0 | 0.8 | 0.3 |

- **The parent reward fails.** The +0.1 per-frame survival bonus dominates the return, and a pipe crash
  (−1) is cheaper than a floor crash (−5).
- **Exploration rates.** With 10% exploration flaps, early episodes still end at the ceiling (staying
  level needs about 1%). The agent first learns to stop hitting the ceiling, then dies at pipes, and only
  under reward C does it learn to pass them.
- **Separation.** The C agent, trained only on Medium, scores Easy > Medium > Hard. This is early
  evidence that the presets are well separated.
- **Instability.** Evaluation scores swing a lot between checkpoints. Phase 4 should summarise a run by
  averaging its last several evaluations, or its area under the curve, rather than by one checkpoint.

**Pilot batch 2** (pipe reward; 2 seeds; the mean of each run's last 5 evaluations at an equal 500k
steps; Medium / Easy / Hard):
- C (update every step): 10.4 / 16.3 / 7.7.
- E (C + 3% exploration flaps): 7.5 / 17.1 / 0.5.
- F (update every 4 steps): 4.9 / 5.3 / 0.4, rising to 11.4 on Medium by 1M.
- G (F + learning rate 4e-4): 3.9 / 23.3 / 0.2.
- H (G + 3% flaps): 6.8 / 37.8 / 0.5.

Updating every 4 steps needs about twice the steps to match C, so its ~3× speed is only about a 1.5× real
gain. The higher learning rate and the lower flap rate don't help. Medium plateaus around 5–12 pipes,
and Easy swings between 0 and 100 from one checkpoint to the next.

**Exploration noise caps training episodes.** C's training episodes average about 1.5 pipes while its
greedy evaluations reach about 10. At epsilon 0.05 with 10% exploration flaps, a stray flap happens about
once every 200 frames (≈1.4 pipes at Medium), and one stray flap is usually fatal. As a result:
- (a) the player rarely trains deep into an episode;
- (b) training-episode scores, which are the difficulty controllers' input, would sit at 1–2 pipes
  regardless of the player's skill.

A lower final epsilon should fix both; it is tested next.

**Action repeat** ([wrappers.py](../src/flappy_dda/env/wrappers.py), `agent.action_repeat`). It is
optional and part of the agent interface. The agent decides every k frames: the action on the first frame,
then no-op, so a flap is still exactly one flap. The training budget now counts game frames, so runs with
different repeats compare at equal interaction.

**Pilot round 3** (pipe reward, 500k frames; Medium / Easy / Hard, mean of the last 5 evaluations):
- C replicated on 4 seeds: 7.4 ± 3.3 / 8.4 / 3.8.
- I (200k buffer): 8.3 / 28.4 / 0.2.
- **J (action repeat 2): 14.7 ± 1.1 / 46.9 / 0.0.**
- K (target sync every 4k): 1.0 / 6.7 / 0.1.

**Pilot round 4** (on top of J):
- J on 4 seeds: 10.5 ± 4.2 on Medium at 500k.
- **O (J + final epsilon 0.01, 4 seeds): 13.7 ± 4.3 at 500k and 13.9 ± 5.8 at 1M on Medium. It plateaus
  by about 500k frames.** Training episodes now average 4–7 pipes instead of 1.5.
- N (O + 200k buffer, 2 seeds): 14.3 ± 8.7 at 1M. No reliable gain.
- Medium-trained players never learn Hard (about 0.6 pipes), which leaves room for a curriculum to help.
- 1M frames takes about 38 minutes per run with 8 runs in parallel.

**Frozen for Phases 3–4** ([train_medium.yaml](../configs/train_medium.yaml),
[default.yaml](../configs/default.yaml)):
- Reward: +1 per pipe, −1 for any collision, no survival bonus.
- Action repeat 2.
- DQN as ported (128-64 MLP, Adam at 1e-4, gamma 0.99 per decision, 50k buffer, batch 64,
  Double-DQN, Huber loss, gradient clipping at 1.0), with one update per decision and a target sync every
  500 decisions.
- Epsilon 1 → 0.01 over 50k decisions (100k frames); 10% of exploratory actions are flaps.
- **Budget: 1M frames.**
- Evaluation every 25k frames on 10 fixed seeds per preset, capped at 100 pipes; success means ≥ 20 pipes.
- **Phase 2 exit met.** Random play scores ≤ 0.12 mean pipes on the evaluation seeds (scripts/eval_baselines.py,
  100 seeds); the frozen setup reaches about 14 on Medium across 4 seeds.

### Phase 3 (2026-12-06, branch `phase-3`), provisional, for review

Controller settings (`configs/train_rule.yaml`, `configs/train_qlearn.yaml`, both inherit
`train_medium.yaml` unchanged):
- **Decision granularity:** one decision every 5 training episodes. The window's mean pipes cleared is the
  performance signal. Every run starts on Easy.
- **Target band: [2, 8] mean pipes per window.**
- **Rule-based:** at or below 2, go easier; at or above 8, go harder; otherwise stay.
- **Q-learning:**
  - 27 states (level × below/inside/above the band × trend down/flat/up versus the last window at the same
    level, ±1 pipe tolerance), with actions Easy/Medium/Hard.
  - Reward = 1 if inside the band + Δpipes / 8 versus the last window at that level − 0.1 per switch.
  - Alpha 0.2, gamma 0.9, epsilon 0.1. The table is learned online, fresh in each run.

Pilots: 2 seeds × {rule, qlearn} × bands {[2,8], [3,15]}, 1M frames (`results/phase3`). The table shows
the mean of the last 5 evaluations; fixed Medium is the Phase 2 reference (4 seeds).

| Condition | Easy | Medium | Hard | Training frames E/M/H |
|---|---|---|---|---|
| Fixed Medium | 15.8 | 13.9 ± 5.8 | 0.6 | 0/100/0% |
| Q-learning [2,8] | 33.1 | 15.3 ± 9.0 | 1.1 | 35/53/12% |
| Rule [2,8] | 68.6 | 4.7 ± 1.2 | 0.8 | 65/35/0% |
| Q-learning [3,15] | 75.3 | 5.8 ± 1.8 | 1.4 | 80/12/8% |
| Rule [3,15] | 56.9 | 3.2 ± 2.6 | 0.0 | 95/5/0% |

- **[3,15] is too demanding.** The player rarely averages 15 pipes over a window during training (epsilon
  0.01 still causes deaths), so both controllers stay mostly on Easy and Medium skill suffers. [2,8]
  matches what training episodes actually reach (4–7 pipes on Medium).
- **Q-learning is non-trivial (exit criterion met).** An early "stay put" phase (staying beat paying the
  switch penalty while nothing was in band) resolved on its own once the player started clearing pipes.
  Both seeds switch often (96 and 309 switches) and end mostly on Medium. The greedy policies are noisy and
  differ between seeds, which is expected from about 400 decisions over 27 states with epsilon 0.1. This
  is a limitation to report, not something to fix.
- **The rule-based controller is conservative.** It almost never reaches Hard and spends about 65% of
  frames on Easy. That is a legitimate baseline behaviour for this band.
- No changes to the Q reward were needed; the candidate fixes (graded reward, optimistic initialisation)
  were not applied.
- Diagnostics: `scripts/controller_report.py` prints per-run level shares, decisions, switches and the
  final greedy Q-policy, and plots the level share over training.

### Phase 4 (2026-12-06, branch `phase-4`), provisional, for review

**Design:**
- 3 conditions (fixed Medium, rule [2,8], Q-learning [2,8]) × 5 seeds (0–4), fresh runs, 1M frames each
  (`results/phase4`).
- Ablation: Q-learning with switch penalty 0, 5 seeds (`results/phase4_ablation`). It ran in the free CPU
  slots.
- Run as 8 parallel single-thread processes, about 40 minutes per run. The main runs plus the ablation
  took about 2 hours in total.

**Measurement:**
- **Final performance:** [reevaluate.py](../scripts/reevaluate.py) scores each run's last 5 checkpoints on
  100 held-out seeds per preset (offset 1,000,000 from the in-training eval seeds), giving 500 episodes per
  run per preset.
- **Statistics:** [phase4_report.py](../scripts/phase4_report.py) reports mean ± 95% t-interval over
  seeds, plus a two-sided exact permutation test against fixed Medium (minimum p with 5 vs 5 is 0.008).
  It also computes frames until the smoothed Medium score reaches 10, the area under the learning curve,
  and level shares and switches.
- **Report copies:** tables in `docs/results/`, figures in `docs/figures/`. The write-up is in
  [report.md](report.md).

**Results** (final held-out mean pipes on Easy / Medium / Hard):

| Condition | Easy | Medium | Hard |
|---|---|---|---|
| Fixed Medium | 14.6 | 13.0 | 0.46 |
| Rule-based | 73.6 | 9.9 | 0.86 |
| Q-learning | 47.2 | 9.3 | 0.96 |
| Q-learning, no penalty | 63.1 | 11.0 | 1.07 |

- **Medium:** no adaptive condition beats fixed Medium (p ≥ 0.29). Fixed Medium reaches a smoothed score
  of 10 by 325k frames, against 500–600k for the adaptive conditions.
- **Easy:** the adaptive conditions are far better (p ≤ 0.032).
- **Hard:** the adaptive conditions are slightly better (p = 0.024–0.063), but every condition clears
  about 1 pipe or less.
- **Q-learning vs rule:** no significant difference on any score. The Q-policies agree across seeds
  barely more than chance (65% majority agreement vs 56–59% chance).
- **Switch penalty:** removing it doubles switching (334 vs 164 per run) and changes nothing else.
- **Determinism:** training is deterministic per seed. The pilot seeds 0–1 reproduced exactly in Phase 4.
- **Net result:** mixed or null. Learned adaptation broadens skill (Easy, a little Hard) at the cost of
  Medium practice, and it adds nothing over the rule.

**Possible extensions** (not run, for discussion with the user):
- A harder target task that fixed training cannot learn within the budget (for example training for Hard).
- A teacher driven by learning progress.
- More seeds, to resolve Medium differences of 2–4 pipes.

### Phase 5 follow-ups (2026-12-06), designed after seeing the Phase 4 results

These are reported separately from the pre-planned comparison.
- **Fixed Hard** (5 seeds, `results/phase4_hard`): is Hard learnable directly? The adaptive runs reached only
  about 1 pipe on Hard.
- **Seeds 5–9** for fixed, rule and Q-learning (`results/phase4_more`), to tighten the intervals. The 5-seed
  analysis stays primary.
- **Why the Phase 4 Q-controller rarely backs off.** Its band reward is +1 inside the band and 0 anywhere
  outside it, so moving from a failing level to an easier one earns nothing unless the easier level lands
  in the band. The switch penalty then makes staying strictly better.
- **Follow-up controllers** ([follow_up.py](../src/flappy_dda/difficulty/follow_up.py)), 5 seeds each,
  `results/phase5_followup`:
  - `qlearn_v2`: graded reward (minus the relative distance outside the band, capped at 1), relative actions
    easier/stay/harder over 9 states (bucket × trend), optimistic Q-values of 2.0, no switch penalty.
  - `lp`: a learning-progress teacher (Matiisen et al., 2017). It picks the level with the largest
    |smoothed change in log(1 + mean pipes)|, with ε = 0.1, and tries unvisited levels first.
  - `random`: a uniform random level each window, to control for variety without adaptation.
- **Outcome (2026-12-07).**
  - Ten seeds confirm the main results.
  - v2 backs off more often but scores no better (Medium 7.1, p = 0.04 below fixed).
  - The learning-progress teacher stays on Easy (Medium 3.2).
  - Random levels match rule and Q-learning on every score.
  - Conclusion: the controller's objective is the limit, not how well the controller pursues it.
- **Target-progress teacher (2026-12-07, requested by the user).** Each window it is rewarded by the change
  in a greedy Medium probe score (8 seeds, not counted in the budget). Result: Medium 2.8, the worst of
  all conditions.
  - The per-window signal (about 0.002, log scale) is far below the probe noise (SD 0.3–0.47).
  - Rewards are anticorrelated (lag-1 r ≈ −0.4), so the teacher chases noise.
- **Very Hard follow-up (2026-12-07, requested by the user; provisional, for review).** Tests the premise
  that a curriculum helps when the target cannot be learned directly. Results in `results/phase6_veryhard`.
  - **Levels:** a gap-only ladder at Hard's 550 px spacing: L1 300, L2 260 (= Hard), L3 = target. Keeping the
    spacing fixed gives transfer its best chance.
  - **Oracle (30 seeds, 100 pipes):** gaps of 220 px and wider are winnable on 30/30 seeds; 200 px on 29/30.
  - **Pilot:** fixed training at 220 and at 200 px (4 seeds each). The target is the narrowest gap that is
    winnable but that fixed training fails to learn in 1M frames.
  - **Pilot result:** a 220 px gap was learned directly (10–19 pipes, 4/4 seeds). A 200 px gap was not: one
    seed never cleared a pipe and the others reached 5–8. Target: 200 px. Ladder: 300 / 260 / 200
    (`configs/presets_ladder200.yaml`). The 200 px pilot runs are the fixed-target seeds 0–3.
  - **Transfer at shared spacing:** some 220-trained players also played the wider gaps well (25–37 pipes),
    unlike the main levels, whose spacing differs.
  - **Main:** fixed target vs rule vs Q-learning (v1, the proposed architecture) vs random level, 5 seeds
    each, on the ladder. Seeds 5–9 added on request (`results/phase6_more`); 10 seeds is the reported analysis.
  - **Outcome (2026-12-07, 10 seeds; report section 6.7, `docs/results/summary_veryhard.csv`).**
    - Very Hard (held-out mean pipes): fixed 7.5, rule 11.6 (p = 0.13), Q-learning 7.1 (p = 0.84), random 7.1
      (p = 0.84). Rule vs Q-learning p = 0.10, vs random p = 0.09.
    - The 5-seed result (rule 15.1 vs 7.1, p = 0.048) did not replicate: seeds 5–9 alone give rule 8.2 vs fixed 7.9.
    - The rule's gain comes from runs that reached L3 and stayed. The 6 runs with ≥ 80% of the last 300k frames
      on L3 averaged 15.8; the other 4 averaged 5.3 (seed 9 reached L3 only at 992k frames). Across adaptive runs,
      late L3 share vs score r = 0.70. This is partly circular: the rule stays on L3 only while the player is in
      or above the band.
    - Q-learning on L3: inside the band it moved easier 76% (rule 5%); below the band it stayed 81% (rule 0%). It
      spent 22% of training on L3. Its band reward does not depend on the level.
    - Easier levels: every adaptive condition is far better (22–32 vs 9–10 pipes, p ≤ 0.036).
    - **Write-up (provisional, for review):** the poster, paper and report present this honestly as suggestive,
      not significant. The conclusion callout became "broadened skill but did not deepen it; even on a target
      too hard to learn directly, only the rule's ladder showed a gain, and only when it reached the target"
      in place of the planned "a three-line rule captures it, the Q-controller doesn't". On the poster, the
      demo moved to column 2 to make room.

### Findings to carry forward

- **Phase 2, exploration** (resolved). Uniform random play hits the ceiling, so exploratory actions now
  flap only 10% of the time and the final epsilon is 0.01.
- **Phase 2, compute.** CPU only: about 640 DQN training steps/s on one thread, and 8 threads is slower.
  Run seeds and conditions as parallel single-thread processes (8 cores). Updating every 4 steps instead of
  every step should give roughly 4× more throughput. The AMD GPU is not worth setting up for a 4→128→64→2
  MLP.
