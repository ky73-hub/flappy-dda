# Learning-Based Dynamic Difficulty Adjustment for Deep Reinforcement Learning Game Agents

*COMP 576 - Fall 2026 - Kishan Yerneni*

> Every number and figure in this report can be regenerated with the commands in Appendix A.

## Abstract

Reinforcement learning players are usually trained at a fixed difficulty, even though their ability
changes during training. This project tests whether a small learned difficulty controller can help.
- **Setup.** A Deep Q-Network learns a Flappy Bird-style game while a 27-state tabular Q-learning
  controller chooses Easy, Medium or Hard every five training episodes. Difficulty changes only the pipe
  gap and the pipe spacing.
- **Comparison.** Fixed Medium, a threshold rule and the Q-learning controller (plus an ablation without
  its switch penalty), at an equal budget of 1M frames, 5 seeds each. Every player is evaluated on the
  same held-out Easy, Medium and Hard episodes.
- **Medium.** Neither adaptive controller improved performance on Medium, the reference level. Fixed
  Medium scored 13.0 mean pipes, against 9.9 for the rule and 9.3 for Q-learning (both p ≥ 0.29), and it
  reached 10 pipes sooner.
- **Easy.** Both adaptive schedules produced much stronger Easy play (73.6 and 47.2 vs 14.6 pipes;
  p ≤ 0.03).
- **Hard.** The adaptive schedules gave a small but consistent gain on Hard (about 0.9–1.1 vs 0.5 pipes),
  though no condition learned Hard in a meaningful sense.
- **Q-learning vs the rule.** Q-learning was statistically indistinguishable from the simple rule on every
  score. Its learned policies were barely more consistent across seeds than chance.
- **Ablation.** Removing the switch penalty doubled the number of switches without changing any score.
- **A target too hard to learn directly** (follow-up, 10 seeds). On a 200 px "Very Hard" gap that fixed
  training fails to learn, reached through a gap-only ladder, the rule raised the mean score on the target
  from 7.5 to 11.6 pipes. The gain is not significant (p = 0.13) and appeared only in runs that reached the
  target and stayed. Q-learning and random levels gained nothing (7.1).

In this setting, a learned difficulty controller broadens the player's skill but does not deepen it, and
it adds nothing over a threshold rule.

## 1. Introduction

Reinforcement learning (RL) agents are usually trained in environments whose difficulty stays fixed, even
though the agent's ability changes a great deal during training. A setting that is too hard early on gives
the learner mostly failures; one that stays easy later offers little new to learn. Dynamic difficulty
adjustment (DDA) and curriculum learning both respond to this mismatch by choosing the next challenge from
the learner's current performance.

This project asks a narrow, testable question: **can a small, interpretable learning agent that picks the
game's difficulty between episodes make a deep RL player learn better than fixed difficulty or a hand-written
threshold rule?** The game is a Flappy Bird-style side-scroller. The player is a Deep Q-Network (DQN), and
the difficulty controller is a 27-state tabular Q-learner that chooses Easy, Medium or Hard. Difficulty
changes only two coupled obstacle parameters (the vertical pipe opening and the horizontal pipe spacing),
while all physics stays fixed. All three conditions share the same player, interaction budget and
evaluation protocol. Every player is evaluated on the same fixed Easy, Medium and Hard settings, so a
controller cannot look good simply by choosing easier pipes.

The contribution is a controlled comparison, not a new algorithm.

## 2. Related work

- **DQN.** Mnih et al. (2015) showed that neural networks can learn action values from game observations,
  using experience replay and a target network.
- **DDA.** Hunicke (2005) argued for matching a game's challenge to the player's ability.
- **Curriculum learning.** The order and difficulty of training examples can affect what a learner
  acquires (Bengio et al., 2009). Teacher-student curriculum learning gives task selection to a separate
  "teacher" process that tracks the student's learning progress (Matiisen et al., 2017), which is the
  closest relative of the controller studied here.
- **Learned task generation.** Related work selects difficulty through learning-based or MDP-guided level
  generation (Biemer & Kearney, 2023) and designs environments adversarially (Dennis et al., 2020).

This study uses a deliberately small instance of the teacher-student idea: three discrete tasks, a tabular
teacher, and a fixed fair evaluation.

## 3. Environment and difficulty

**Game.** A Gymnasium environment rewritten from the author's earlier project (Personal-Game-Designer).
- Physics is in float pixels: gravity 0.25 px/frame², flap velocity −12 px/frame, pipe speed 5 px/frame,
  pipe width 104 px, bird hitbox 68×48 px at x = 100, playfield height 900 px.
- An episode ends on contact with a pipe, the floor or the ceiling.
- Gap centres are drawn uniformly from [250, 650] px, one draw per pipe from a seeded generator. A given
  seed therefore produces the same sequence of gap centres under every difficulty, and only the geometry
  around them changes.

**Difficulty presets.** Difficulty is a pair (pipe gap, pipe spacing), fixed for the whole episode and
changed only at reset. All other mechanics are identical across presets.

| Level | Gap (px) | Spacing (px) | Winnable, 100 pipes (30 seeds) | Room for error (mean reachable states) |
|---|---|---|---|---|
| Easy | 400 | 850 | 30/30 | 12.8k |
| Medium | 300 | 720 | 30/30 | 9.6k |
| Hard | 260 | 550 | 30/30 | 6.5k |

The presets were chosen with an exhaustive feasibility oracle.
- **The oracle.** It tracks every reachable (height, velocity) state frame by frame and reports whether any
  action sequence clears a given number of pipes. The mean size of the reachable set measures room for
  error.
- **A sweep** of gap 240–400 px × spacing 400–800 px showed that tight spacing combined with a narrow gap
  can make pipe sequences impossible: two consecutive gap centres can differ by 400 px, and close pipes
  leave no time to climb or fall that far.
- **The chosen presets** are all winnable on every tested seed and strictly ordered by room for error.
  Medium equals the original game's default. Because spacing changes the number of pipes per second,
  survival time is not used as a metric; pipes cleared is.

**Observation (7 features, normalised).**
- Bird height and vertical velocity.
- Horizontal distance to the next pipe.
- Room above and room below the bird inside the next gap. Their sum reveals the gap size.
- Horizontal distance to the pipe after next, and that pipe's gap centre relative to the bird.

The second pipe matters because, at Hard spacing, the next obstacle is close behind the current one.

**Reward.** +1 per pipe cleared, −1 on any collision, 0 otherwise. The parent project's reward
(+0.1 per surviving frame, −5 for floor and ceiling) failed in pilots: the survival bonus dominated the
return, and crashing into a pipe was "cheaper" than crashing into the floor.

## 4. Player: DQN

- **Network.** An MLP (7 → 128 → 64 → 2, ReLU) maps the observation to Q-values for {no-op, flap}.
- **Training.** Double-DQN targets, Huber loss, Adam (learning rate 1e-4), gradient clipping at 1.0,
  discount 0.99 per decision, a 50k replay buffer, batch size 64, one gradient update per decision, and a
  target-network sync every 500 decisions.
- **Action repeat 2.** The agent decides every 2 frames: the chosen action on the first frame, then a
  no-op. A flap is still a single impulse.
- **Exploration.** Epsilon decays linearly from 1 to 0.01 over 50k decisions (100k frames). Random actions
  flap only 10% of the time, because uniformly random flapping pins the bird to the ceiling.

These settings were frozen after four pilot rounds at fixed Medium (Appendix B) and are identical in every
condition. Two pilot findings shaped the study:
1. **The final epsilon matters.** At epsilon 0.05, one stray flap usually ends the episode, so training
   episodes averaged about 1.5 pipes regardless of the player's skill. That would have hidden real
   progress from the difficulty controllers. At epsilon 0.01, training episodes average 4–7 pipes.
2. **Medium-trained players never learn Hard.** About 0.6 pipes at 1M frames, which leaves room for a
   curriculum to help.

**Budget.** 1M game frames per run, counted in frames rather than decisions so that all conditions get the
same interaction. Training episodes are truncated at 200 pipes.

## 5. Difficulty controllers

All controllers sit behind one interface. `select()` returns the level for the next training episode, and
`observe(episode)` receives its result. The adaptive controllers decide once per **window of 5 training
episodes**, using the window's mean pipes cleared, and every run starts on Easy. Difficulty therefore never
changes during an episode. Both adaptive controllers use the same **target band [2, 8] pipes**, picked in
pilots (Section 6.1).

1. **Fixed Medium (control).** Always Medium.
2. **Rule-based.** After each window: if mean pipes ≥ 8, go one level harder; if ≤ 2, go one level
   easier; otherwise stay.
3. **Tabular Q-learning.**
   - **State (27):** the window's level × its performance bucket × its trend.
     - Performance bucket: below the band (< 2), inside [2, 8], or above (> 8).
     - Trend: change in mean pipes versus the previous window at the same level. "Flat" means within ±1
       pipe, or no earlier window at that level.
   - **Actions (3):** the level for the next window.
   - **Reward for a window, credited to the action that chose its level:**
     - +1 if its mean pipes fell inside the band;
     - + (change versus the previous window at the same level) / 8, a learning-progress term;
     - − 0.1 if its level differs from the previous window's.
   - **Learning:** one-step Q-learning, α = 0.2, γ = 0.9, ε-greedy with ε = 0.1 and random tie-breaking,
     zero-initialised.
   - **Online:** the table is learned fresh in each run, alongside the player.

   A controller rewarded only for the player's survival would learn to choose Easy forever. Here Easy stops
   paying once the player clears it comfortably, because performance rises above the band.

**Caveat.** The player keeps changing, so the controller is solving a non-stationary problem with only
about 400 decisions per run.

## 6. Results

### 6.1 Pilot: choosing the target band

Two seeds per controller per band, 1M frames. The table reports each run's mean over its last 5
evaluations, averaged across seeds; fixed Medium is the Phase 2 reference (4 seeds).

| Condition | Easy | Medium | Hard | Training frames at Easy / Medium / Hard |
|---|---|---|---|---|
| Fixed Medium | 15.8 | 13.9 ± 5.8 | 0.6 | 0 / 100 / 0% |
| Q-learning, band [2, 8] | 33.1 | 15.3 ± 9.0 | 1.1 | 35 / 53 / 12% |
| Rule-based, band [2, 8] | 68.6 | 4.7 ± 1.2 | 0.8 | 65 / 35 / 0% |
| Q-learning, band [3, 15] | 75.3 | 5.8 ± 1.8 | 1.4 | 80 / 12 / 8% |
| Rule-based, band [3, 15] | 56.9 | 3.2 ± 2.6 | 0.0 | 95 / 5 / 0% |

With the [3, 15] band, both controllers kept the player on Easy for 80–95% of training, because training
episodes rarely average 15 pipes. Medium skill suffered as a result. The [2, 8] band matches what training
episodes actually reach and was used for the main experiment.

### 6.2 Main comparison

**Protocol.**
- Five seeds per condition, 1M frames each. Seeds 0–4 are shared across conditions.
- **Final performance:** each run's last 5 checkpoints (900k–1M frames), evaluated greedily on 100
  held-out seeds per preset. That is 500 episodes per run per preset, capped at 100 pipes.
- **Statistics:** mean over seeds with a 95% t-interval (n = 5; lower bounds clipped at 0), and a
  two-sided exact permutation test against fixed Medium over all 252 relabelings. With 5 vs 5 seeds, the
  smallest attainable p is 0.008.
- **Multiple comparisons:** many metrics are tested, so p-values are descriptive, not confirmatory.

**Table 1. Final mean pipes cleared on held-out seeds (95% CI; p vs fixed Medium).**

| Condition | Easy | Medium | Hard |
|---|---|---|---|
| Fixed Medium | 14.6 [0, 33.3] | **13.0** [7.0, 18.9] | 0.46 [0.05, 0.87] |
| Rule-based | **73.6** [49.3, 97.9]; p = 0.008 | 9.9 [2.5, 17.3]; p = 0.39 | 0.86 [0.47, 1.25]; p = 0.063 |
| Q-learning | 47.2 [16.6, 77.7]; p = 0.032 | 9.3 [2.0, 16.5]; p = 0.29 | 0.96 [0.75, 1.17]; p = 0.024 |
| Q-learning, no switch penalty | 63.1 [33.6, 92.7]; p = 0.016 | 11.0 [8.1, 13.9]; p = 0.42 | **1.07** [0.79, 1.35]; p = 0.024 |

**Table 2. Success rate (episodes reaching ≥ 20 pipes) and learning speed.**

| Condition | Easy success | Medium success | Frames until smoothed Medium score ≥ 10 | Medium area under curve |
|---|---|---|---|---|
| Fixed Medium | 17% | **21%** | **325k** (5/5 runs) | **10.6** |
| Rule-based | **82%** (p = 0.008) | 14% (p = 0.35) | 606k (4/5 runs; p = 0.024) | 7.8 (p = 0.25) |
| Q-learning | 58% (p = 0.024) | 13% (p = 0.25) | 506k (4/5 runs; p = 0.28) | 7.5 (p = 0.17) |
| Q, no switch penalty | 73% (p = 0.008) | 16% (p = 0.33) | 530k (5/5 runs; p = 0.13) | 8.1 (p = 0.23) |

No condition reached 20 pipes in any Hard episode. "Smoothed" means a rolling mean of 4 consecutive
evaluations; the run count shows how many runs ever reached the threshold, and the mean is over those runs.
The area under the curve is the mean of all 40 evaluations during training.

![Learning curves](figures/curves.png)

*Figure 1. Greedy evaluation during training (10 seeds per preset every 25k frames; rolling mean of 4
evaluations per run; mean over 5 runs with a 95% CI band).*

![Final performance per seed](figures/final.png)

*Figure 2. Final held-out performance per seed (dots), with the condition mean and 95% CI (black).*

**Findings.**
1. **No gain on the reference level.**
   - Both adaptive controllers finished below fixed Medium on Medium (9.3–11.0 vs 13.0 pipes). Every
     difference is well inside the seed-to-seed spread (p ≥ 0.29).
   - Fixed Medium also learned Medium fastest. Its smoothed score passed 10 pipes at 325k frames, against
     500–600k for the adaptive conditions, which spent most of their first 300–400k frames on Easy
     (Figure 3).
   - The adaptive players had less than half the Medium practice (41–48% of frames) yet reached roughly
     70–85% of fixed Medium's final Medium score. This suggests some transfer from Easy, but not enough
     to make up the difference.
2. **Much better on Easy.**
   - Every adaptive condition far exceeded fixed Medium on Easy.
   - Fixed Medium players generalised poorly to the *easier* setting: 14.6 pipes on Easy against 13.0 on
     Medium. Across its seeds, Easy and Medium scores were inversely related: the best Medium player
     (17.8) scored 5.9 on Easy, and the worst (5.6) scored 40.2.
   - A likely cause is that Easy's wider gaps and larger spacing produce observations outside the
     Medium-only training distribution (for example, room-above and room-below values never seen at
     Medium).
3. **A small, consistent gain on Hard, but the adaptive players never learn Hard.**
   - The adaptive players roughly doubled fixed Medium's Hard score, with the Q-learning variants'
     intervals clear of fixed Medium's mean. In absolute terms, though, every condition clears about 1
     pipe on Hard.
   - Q-learning sent 12% of training frames to Hard against the rule's 2% (p = 0.008), with no
     measurable payoff (0.96 vs 0.86 pipes, p = 0.60).
   - **Follow-up: Hard is learnable directly.** Five players trained only on Hard (added after the main
     comparison) reached 37.7 pipes on Hard (95% CI [16.2, 59.2]; 56% of episodes ≥ 20 pipes; every seed
     beat every other condition, p = 0.008).
   - **Skill does not transfer.** The same Hard-trained players scored 0.16 on Easy and 0.34 on Medium.
     Together with the Medium-trained players' weakness on Easy, this shows each player is good only at
     the level it practised.
   - The "Hard" preset, hardest by the oracle's room for error, was not hardest for the learner:
     Hard-trained players scored higher on Hard than Medium-trained players on Medium. A plausible cause
     is that closer pipes give more reward per frame.
4. **Q-learning ≈ rule.** A direct Q-learning vs rule-based test found no significant difference on any
   score (Easy p = 0.10, Medium p = 0.87, Hard p = 0.60).
5. **The pilots were misleading.** In the 2-seed pilot (Section 6.1), Q-learning looked best on Medium
   (15.3). With 5 seeds it was not. Seeds 0–1 are identical runs in both experiments (training is
   deterministic), so the change comes entirely from adding seeds 2–4. This is a concrete example of why
   2-seed comparisons are unreliable here.

### 6.3 Controller behaviour

![Share of training frames per level](figures/levels.png)

*Figure 3. Share of each run's training frames at each level, in 50k-frame bins (adaptive runs only).*

**Rule-based** (51 / 47 / 2% of frames at Easy / Medium / Hard; 81 switches per run on average). It
produces a recognisable curriculum: Easy until the player averages 8 pipes there (Easy is under half the frames from 200–500k frames on),
then mostly Medium, with brief returns to Easy after bad windows and only occasional, short Hard windows.
Hard is visited rarely because the player almost never averages 8 pipes on Medium during training.

**Q-learning** (47 / 41 / 12%; 164 switches). Its schedule is irregular and differs a lot between seeds:
Medium share ranges from 21% to 61%, and switch counts from 96 to 309. Each run makes only about 370–570
decisions over 27 states with ε = 0.1, so the final Q-tables are lightly trained.
- **Agreement:** across the 5 seeds, the final greedy actions agree with the per-state majority in 65% of
  visited states, only slightly above the 56–59% expected if each seed chose at random among three
  actions.
- **Rules all seeds share:**
  - stay on Easy when below the band and flat (5/5);
  - stay on Medium when below the band and flat (5/5);
  - leave Easy when above the band (4–5/5 choose Medium or Hard);
  - leave Hard when below the band (most seeds).
- **Elsewhere,** for example what to do when inside the band on Medium, the seeds disagree.

The "stay when below" rule comes from the switch penalty and the zero-initialised table: when nothing is in
band, staying (reward 0) beats paying 0.1 to switch.

### 6.4 Ablation: no switch penalty

Setting the switch penalty to 0 (5 seeds):
- **Switching:** doubled to 334 per run (vs 164, p = 0.016 against Q-learning with the penalty).
- **Scores:** no significant change on any preset (Easy p = 0.33, Medium p = 0.59, Hard p = 0.41 vs
  Q-learning).
- **Time per level:** about the same (42 / 48 / 10%).
- **Policies:** no more consistent than chance (61% majority agreement), including several seeds whose greedy
  action jumps from Easy straight to Hard while below the band.

The penalty therefore controls how often the controller switches but has no detectable effect on how
well the player learns. The DQN appears robust to frequent level changes between episodes.

### 6.5 Replication: ten seeds

After the main analysis we trained five more seeds (5–9) of the three main conditions and pooled them with
seeds 0–4. The ten-seed numbers come from the same held-out re-evaluation (results in
`docs/results/summary_10seed.csv`). The five-seed results above remain the primary analysis.

| Condition | Easy | Medium | Hard | Frames to reach 10 on Medium | Frames E / M / H |
|---|---|---|---|---|---|
| Fixed Medium | 21.1 [2.2, 40.0] | 11.6 [8.1, 15.1] | 0.66 [0.34, 0.98] | 385k (10/10) | 0 / 100 / 0% |
| Rule-based | 56.7 [38.2, 75.2], p = 0.009 | 9.2 [5.9, 12.6], p = 0.28 | 0.82 [0.65, 0.98], p = 0.35 | 622k (8/10), p < 0.001 | 53 / 46 / 2% |
| Q-learning | 56.2 [41.1, 71.2], p = 0.006 | 9.9 [6.5, 13.2], p = 0.42 | 1.02 [0.90, 1.14], p = 0.030 | 644k (9/10), p = 0.011 | 53 / 36 / 10% |

*Mean held-out pipes with 95% CI; p-values are exact permutation tests against fixed Medium
(C(20, 10) = 184,756 relabellings).*

- **The main conclusions hold.**
  - Both adaptive controllers are much better on Easy.
  - Neither differs from fixed Medium on Medium.
  - Both are slower to reach 10 pipes on Medium.
- **Hard:**
  - Q-learning's small gain on Hard holds (p = 0.030).
  - The rule's gain on Hard is no longer significant (p = 0.35; it was p = 0.063 with five seeds).
  - With ten seeds Q-learning also edges out the rule on Hard (1.02 vs 0.82, p = 0.04). This is the only
    Q-learning versus rule difference.
  - The difference is a fraction of one pipe, and neither controller gets anywhere near fixed Hard (37.7).
- **No other Q-learning versus rule difference:** Easy p = 0.96, Medium p = 0.77, frames to reach p = 0.83.

### 6.6 Follow-up controllers: can the controller be fixed?

These four controllers were designed after seeing the results above, so they are exploratory. Each was run with 5 seeds (0–4), the
same budget and the same held-out evaluation (`docs/results/summary_followup.csv`). The code is in
[`follow_up.py`](../src/flappy_dda/difficulty/follow_up.py).
- **Q-learning v2 (graded reward).** This version targets the reason the first controller did not back off:
  the old reward paid 0 anywhere outside the band, so no move away from a failing level was ever rewarded.
  - Reward: +1 inside the band; outside it, minus the relative distance to the band (capped at 1); plus a
    progress term. No switch penalty.
  - Actions: relative moves (easier / stay / harder) over 9 level-free states (band bucket × trend).
  - Optimistic initial Q-values of 2.0.
- **Learning-progress teacher** (after Matiisen et al., 2017). It chooses the level whose
  log(1 + mean pipes) is changing fastest (smoothed per level, ε = 0.1).
- **Random level.** A uniformly random level for every 5-episode window. This control has variety but no
  adaptation.
- **Target-progress teacher.** Rewarded directly for what we care about: improvement on Medium.
  - After each window it plays 8 greedy Medium probe games. They use seeds disjoint from training and
    evaluation, the player does not learn from them, and they are not counted in the budget.
  - It credits the level just practised with the change in log(1 + mean probe pipes).
  - It picks the level with the best running average (α = 0.3, ε = 0.1, optimistic start).
  - Unlike the others, it gets extra information: the probe scores.

| Condition | Easy | Medium | Hard | Frames E / M / H | Switches |
|---|---|---|---|---|---|
| Fixed Medium | 14.6 | 13.0 | 0.46 | 0 / 100 / 0% | 0 |
| Rule-based | 73.6, p = 0.008 | 9.9, p = 0.39 | 0.86, p = 0.063 | 51 / 47 / 2% | 81 |
| Q-learning | 47.2, p = 0.032 | 9.3, p = 0.29 | 0.96, p = 0.024 | 47 / 41 / 12% | 164 |
| Q-learning v2 | 41.7, p = 0.032 | 7.1, p = 0.040 | 0.85, p = 0.056 | 65 / 31 / 3% | 177 |
| Learning progress | 50.2, p = 0.024 | 3.2, p = 0.008 | 0.64, p = 0.32 | 78 / 17 / 6% | 72 |
| Random level | 58.9, p = 0.008 | 9.1, p = 0.21 | 1.06, p = 0.024 | 65 / 24 / 10% | 268 |
| Target progress | 38.0, p = 0.024 | 2.8, p = 0.008 | 1.02, p = 0.12 | 60 / 23 / 17% | 92 |

*Mean held-out pipes over 5 seeds; p against fixed Medium (exact permutation test).*

- **v2 backs off much more often, but scores did not improve.** In pooled decisions it now leaves a failing
  Hard 64% of the time (v1: 38%) and a failing Medium 32% of the time (v1: 4%). Two problems remain:
  - After Medium windows above the band it now moves harder 65% of the time (v1 moved *easier* 46% of the time).
  - From a failing Easy it moves *harder* 56% of the time. Its states do not include the level, so "below
    the band" on Easy shares values with "below the band" on Medium, where moving easier is right; on Easy,
    "easier" does nothing.

  It spent 65% of training on Easy and finished below fixed Medium on Medium (7.1 vs 13.0, p = 0.040). It does
  not differ from the original Q-learner on any score (p ≥ 0.24).
- **The learning-progress teacher was the worst on Medium** (3.2 pipes, p = 0.008; below Q-learning,
  p = 0.016). Easy scores swing most, so it kept seeing "progress" there and spent 78% of training on Easy.
- **Random levels matched both adaptive controllers on every score**:
  - against the rule: Easy p = 0.22, Medium p = 0.80, Hard p = 0.33;
  - against Q-learning: p ≥ 0.45.

  Random levels give the same broad Easy and Hard gains and the same Medium cost. These gains come from
  *training on several levels*, not from *choosing the levels adaptively*.
- **The target-progress teacher was worst on Medium** (2.8 pipes, p = 0.008; below Q-learning and random
  levels, both p = 0.008). Its reward signal shows why:
  - **Tiny signal.** Over a run, the Medium probe score rose by about 0.001–0.004 (log scale) per 5-game
    window on average.
  - **Much larger noise.** The window-to-window changes had a standard deviation of 0.31–0.47, more than
    100 times the average gain (about 150 times overall).
  - **No level stood out.** The mean reward after Easy, Medium and Hard windows differed by less than 0.05 in
    every run.
  - **It chased noise.** Consecutive rewards were negatively correlated (lag-1 autocorrelation −0.36 to
    −0.47, close to the −0.5 expected when differencing pure noise). A level practised just after a lucky
    probe was penalised whatever it did.

  The teacher therefore wandered. In one run 78% of its games in the last third of training were on Hard; in
  another, 82% were on Easy. Its final values favoured different levels in different runs. Within one 1M-frame run, the effect
  of five games of practice on any level is far below what a probe can measure. Even a teacher with the
  right objective cannot learn which level helps.

### 6.7 Very Hard: a target too hard to learn directly

A curriculum should help most when the target cannot be learned directly. That is not true of Medium (fixed
training learns it) or of Hard (fixed Hard reaches 37.7 pipes). This follow-up builds a target that fixed
training fails to learn. It was designed after the results above, so it is exploratory. Results are in
`results/phase6_veryhard` (seeds 0–4) and `results/phase6_more` (seeds 5–9); the tables are
`docs/results/summary_veryhard.csv` and `per_run_veryhard.csv`.

**Levels.** A gap-only ladder at Hard's 550 px spacing (`configs/presets_ladder200.yaml`): L1 300 px, L2 260 px
(Hard's gap) and L3 200 px, "Very Hard", the target. Holding the spacing fixed gives transfer between levels its
best chance. The YAML keys stay easy/medium/hard, so the `hard_*` columns in the tables mean Very Hard.

**Choosing the target.**
- **Oracle** (30 seeds, up to 100 pipes, `results/phase6_veryhard/oracle.csv`): gaps of 220 px and wider are
  winnable on 30/30 seeds; 200 px on 29/30 (the other seed allows at most 26 pipes); 180 px on 26/30.
- **Pilot** (fixed training, 4 seeds each): a 220 px gap was learned directly (10–19 held-out pipes); a 200 px gap
  was not (0–8). So the target is 200 px, the narrowest tested gap that is winnable but not learned directly in
  1M frames. The 200 px pilot runs are fixed seeds 0–3; the 220 px pilot runs are not part of the comparison.

**Comparison.** Fixed Very Hard, the rule, Q-learning (the original controller) and random levels, 10 seeds each
(seeds 5–9 were run after seeds 0–4 had been analysed). Same budget, band [2, 8], window and held-out
evaluation as before.

| Condition | Very Hard | L1 (300 px) | L2 (260 px) | Frames on VH | Switches |
|---|---|---|---|---|---|
| Fixed Very Hard | 7.5 [4.4, 10.6] | 9.3 | 9.6 | 100% | 0 |
| Rule-based | 11.6 [6.7, 16.5], p = 0.13 | 25.6, p = 0.008 | 22.9, p = 0.008 | 34% | 45 |
| Q-learning | 7.1 [4.0, 10.2], p = 0.84 | 30.6, p < 0.001 | 21.6, p = 0.036 | 22% | 180 |
| Random level | 7.1 [4.3, 10.0], p = 0.84 | 31.8, p < 0.001 | 25.9, p = 0.002 | 23% | 437 |

*Mean held-out pipes over 10 seeds (95% CI); p against fixed Very Hard (exact permutation test over all
184,756 relabellings).*

![Very Hard ladder](figures/veryhard.png)

*Left: final held-out score on Very Hard per seed, with the mean and 95% CI. Right: greedy score on Very Hard
during training (rolling mean of four evaluations per run, mean of 10 runs).*

- **The rule's gain is not significant with 10 seeds.** It raised the mean Very Hard score from 7.5 to 11.6
  pipes (p = 0.13). The first five seeds suggested a clear gain (15.1 vs 7.1, p = 0.048); seeds 5–9 alone gave
  8.2 vs 7.9. The first result did not replicate at that size.
- **The gain came from runs that reached the target and stayed.**
  - The six rule runs that spent at least 80% of the last 300k frames on Very Hard scored 10.6–22.6 (mean 15.8).
  - The other four scored 1.2–10.1 (mean 5.3). Seed 9 reached Very Hard only at 992k frames; seeds 5 and 6 spent
    under half of their late training there.
  - Across all 30 adaptive runs, the share of late training on Very Hard correlates with the final score
    (r = 0.70). This is exploratory and partly circular: the rule stays on Very Hard only while the player
    stays in or above the band, so a stronger player both stays longer and scores higher.
- **Q-learning and random levels gained nothing on Very Hard** (both 7.1, p = 0.84). The rule was ahead of both,
  though not significantly (vs Q-learning p = 0.10, vs random p = 0.09).
- **The Q-controller's decisions on Very Hard were the reverse of the rule's** (pooled over 10 runs):

  | Window on Very Hard | Q-learning | Rule |
  |---|---|---|
  | Inside the band (n = 326 / 725) | moved easier 76%, stayed 24% | moved easier 5%, stayed 95% |
  | Below the band (n = 1,867 / 137) | stayed 81%, moved easier 19% | moved easier 100% |

  Its band reward does not depend on the level, so an easier level that keeps the player in the band pays as
  much as the target. Below the band, as on the main levels, every move pays 0 and switching costs 0.1, so it
  stays. It spent 22% of training on Very Hard, and only 11–41% of the last 300k frames (mean 19%).
- **Every adaptive schedule was far better on the two easier levels** (22–32 vs 9–10 pipes, p ≤ 0.036). Players
  trained only on the 200 px gap play wider gaps poorly, even at the same spacing.

**Summary.** With a target that fixed training cannot learn, the rule's ladder is the only condition with a gain on
the target. The gain is about half again the fixed score, varies a lot between seeds, is not significant with
10 seeds, and appears only when the rule reaches the target early enough to practise it. The learned Q-controller
and random levels give the broad gains on the easier levels but nothing on the target.

## 7. Discussion

**Does learned difficulty adjustment help?** Not in this setting.
- **Reference level.** The Q-learning controller did not improve performance on Medium. It learned Medium
  more slowly than fixed training did, and it was indistinguishable from a three-line threshold rule.
- **Breadth.** Both adaptive schedules did change *what* the player learned. They traded Medium practice
  for far stronger Easy play and slightly better Hard play: broader skill, not deeper.

This is the "mixed or no clear effect" outcome the proposal anticipated, and it is informative about when
a learned teacher is worth its complexity.
- **A target too hard to learn directly** (Section 6.7). Only the rule's ladder showed a gain on the target
  (11.6 vs 7.5 pipes), it was not significant with 10 seeds (p = 0.13), and it appeared only in runs that
  reached the target in time. The learned controller gained nothing there.

**Why no benefit?**
1. **The curriculum's premise does not hold for Medium.** A curriculum helps when the target task is too
   hard to learn directly. Here a DQN learns Medium from scratch: fixed Medium passes 10 pipes by about
   325k frames. Spending early training on Easy only delays Medium practice. When the premise does hold
   (Very Hard, Section 6.7), the rule's ladder helped in the runs that climbed to the target early and stayed,
   and not in the runs that got there late. On average the gain was about half the fixed score, with large
   variation between seeds.
2. **Skill is level-specific, so a curriculum mostly divides practice time.** Hard is learnable directly
   (fixed Hard: 37.7 pipes), but Hard-trained players cannot play the easier levels, and Medium-trained
   players are weak on Easy. With so little transfer, earlier levels give little to build on. The adaptive
   controllers spent only 2–12% of training on Hard, far too little to learn it.
3. **The teacher's learning problem is small, short and non-stationary.**
   - **Short.** About 400 decisions per run, from rewards that depend on a player who keeps changing.
   - **Noisy.** Window averages of 5 training episodes are noisy performance signals, because even
     ε = 0.01 exploration ends some episodes early.
   - **Result.** The learned policies are barely more consistent across seeds than chance. What the Q-controller adds
     over the rule is mostly extra randomness: more switches and more Hard visits, with no evident benefit.
4. **The player tolerates switching.** Removing the switch penalty doubled switching with no measurable
   cost, so the penalty matters for readability, not for learning.
5. **On the main levels, adaptation itself added nothing measurable.** Random levels did as well as both
   adaptive controllers (Section 6.6). A controller that tracks its objective better (v2) or chases learning
   progress did not help either. Keeping the player "challenged" does not make it better at a level it is not
   practising. On the Very Hard ladder the rule was ahead of random levels by 4.5 pipes (p = 0.09), so
   adaptation may matter when the target needs preparation.
6. **Even the right objective cannot be learned within one run.** A teacher rewarded directly for Medium
   progress faced a signal about 150 times smaller than the noise in its measurements. Within one run there
   is not enough information to discover which level helps.
7. **The band reward does not value the target.** On Very Hard the Q-controller left the target 76% of the
   time when the player was in the band, because an easier level that also kept the player in the band paid
   the same. Below the band it stayed 81% of the time, for the same reason as on the main levels. A teacher
   for a hard target needs a reward that values time on the target, not only being in the band.

**What would give a learned teacher a better chance?**
- **More seeds on the Very Hard ladder.** The rule's gain there (about 4 pipes; seed SD 4.3 for fixed, 6.8 for
  the rule) would need roughly 30 seeds per condition for 80% power at p < 0.05.
- **A teacher that values the target.** For example a reward for time on the target while the player is in the
  band, so that the controller climbs and stays as the rule does.
- **Fewer, longer teacher decisions**, so that the effect of practice exceeds measurement noise (Section
  6.6). Alternatively, a teacher trained across many runs instead of within one.
- **More decisions per run**, for example deciding every episode, or a teacher whose table carries over
  between runs.
- **Longer budgets and more seeds.** Five seeds can only detect large effects; the Medium differences here
  (about 2–4 pipes) would need many more seeds to resolve.

### Limitations

- **Coupled parameters.** Gap and spacing change together, so the study cannot separate their effects.
- **Narrow scope.** One small game, three discrete levels, and one player architecture.
- **AI player.** Results about an AI player say nothing about what human players find engaging.
- **Short, non-stationary controller learning.** Each controller learns online from about 400 decisions
  while the player changes underneath it. The learned Q-tables are noisy and differ between seeds.
- **Small sample.** Five seeds per condition gives low statistical power, and DQN evaluation scores
  fluctuate strongly between checkpoints. Results are summarised over several checkpoints and many
  held-out seeds to reduce this.
- **Band edge.** The band's edges are treated slightly differently by the two controllers. A window mean
  of exactly 2 or 8 counts as "inside" for Q-learning but triggers a move for the rule-based controller.
- **Single settings.** One band and one window size were used for the main comparison, chosen from a small
  pilot. A different band could favour the adaptive controllers.

## References

- Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum learning. *Proceedings of ICML*, 41–48.
- Biemer, C. F., & Kearney, J. K. (2023). Dynamic difficulty adjustment via procedural level generation guided by a Markov decision process for platformers and roguelikes. *Proceedings of AIIDE.*
- Dennis, M., et al. (2020). Emergent complexity and zero-shot transfer via unsupervised environment design. arXiv:2012.02096.
- Hunicke, R. (2005). The case for dynamic difficulty adjustment in games. *Proceedings of ACE.*
- Matiisen, T., Oliver, A., Cohen, T., & Schulman, J. (2017). Teacher-student curriculum learning. arXiv:1707.00183.
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.

## Appendix A: Reproducing the results

Training is deterministic given the seed: re-running a configuration with the same seed reproduces its
episode and evaluation logs exactly (checked on two pilot/main pairs). Each 1M-frame run takes about
40 minutes on one CPU thread (i5-1135G7, 8 runs in parallel).

```bash
# Main runs: 3 conditions x 5 seeds, 1M frames each
for s in 0 1 2 3 4; do
  python scripts/train.py --config configs/train_medium.yaml --name p4_fixed  --seed $s --out results/phase4
  python scripts/train.py --config configs/train_rule.yaml   --name p4_rule   --seed $s --out results/phase4
  python scripts/train.py --config configs/train_qlearn.yaml --name p4_qlearn --seed $s --out results/phase4
done
# Ablation: Q-learning without the switch penalty
for s in 0 1 2 3 4; do
  python scripts/train.py --config configs/train_qlearn.yaml --name p4abl_qlearn_nopenalty --seed $s \
    --out results/phase4_ablation --set train.controller_params.switch_penalty=0.0
done
python scripts/reevaluate.py results/phase4 results/phase4_ablation --last-k 5 --seeds 100
python scripts/phase4_report.py results/phase4 results/phase4_ablation --out results/phase4/report \
    --order p4_fixed p4_rule p4_qlearn p4abl_qlearn_nopenalty            # Tables 1-2, Figures 1-2
python scripts/controller_report.py results/phase4/p4_rule_* results/phase4/p4_qlearn_* \
    --out results/phase4/report/levels.png --policy                       # Figure 3, Q-policies
python scripts/check_presets.py   # preset feasibility and room-for-error table
# Very Hard follow-up (Section 6.7): ladder 300 / 260 / 200 px gap at 550 px spacing
python scripts/check_presets.py --seeds 30 --out results/phase6_veryhard/oracle.csv \
    --candidate g180=180/550 --candidate g200=200/550 --candidate g220=220/550 --candidate g240=240/550 \
    --candidate g260=260/550 --candidate g300=300/550 --candidate g360=360/550
for c in fixed rule qlearn random; do for s in 0 1 2 3 4 5 6 7 8 9; do
  python scripts/train.py --config configs/train_vh_$c.yaml --name p6_vh_$c --seed $s --out results/phase6_more
done; done   # seeds 0-4 were originally written to results/phase6_veryhard
python scripts/reevaluate.py results/phase6_veryhard results/phase6_more --last-k 5 --seeds 100
python scripts/phase4_report.py results/phase6_veryhard results/phase6_more --out results/phase6_report_10 \
    --order p6_vh_fixed p6_vh_rule p6_vh_qlearn p6_vh_random --reference p6_vh_fixed --smooth 4
python scripts/make_figures.py --out docs/figures --veryhard   # Very Hard figure
```

Per-run and summary tables for this report are in `docs/results/per_run.csv` and
`docs/results/summary.csv` (main comparison), `*_10seed.csv`, `*_followup.csv` and `*_veryhard.csv`.

## Appendix B: Player pilot summary

See `docs/plan.md`, Phase 2 decision log, for all four pilot rounds. In brief:
- The pipe reward was needed.
- Action repeat 2 was the largest single gain.
- A final epsilon of 0.01 was needed for informative training episodes.
- A larger buffer, a higher learning rate, a slower target sync and less frequent updates did not help.
