# Learning-Based Dynamic Difficulty Adjustment for Deep Reinforcement Learning Game Agents

*COMP 576 - Fall 2026 - Kishan Yerneni*

## Abstract

Reinforcement learning agents are usually trained in environments whose difficulty stays fixed, even though an agent's abilities change during training. A fixed game may be too difficult early on and too easy later. This project will investigate whether a second learning agent can adjust game difficulty to support the training of a deep reinforcement learning player. I will build a Flappy Bird-style game and train a Deep Q-Network (DQN) to control the bird. A separate tabular Q-learning controller will select among three difficulty levels based on the player's recent performance. Difficulty will change only through the vertical opening between pipes and the horizontal distance between consecutive pipe pairs; speed and physics will remain constant. I will compare learned adaptation with fixed difficulty and a rule-based controller, measuring learning progress, reliability, and performance on common evaluation settings. The goal is not to introduce a new RL algorithm, but to test whether a small learned difficulty policy can provide a useful training curriculum.

## Background and Motivation

In a Flappy Bird-style game, the player must repeatedly decide whether to flap while passing through narrow gaps between moving obstacles. A deep reinforcement learning model can learn this behavior through trial and error, but the training environment strongly affects what the model experiences. If gaps are too narrow at the beginning, the player may encounter mostly failures. If the game remains easy after the player improves, training may offer too little new challenge. The central question is: can a second agent learn when to make the game easier or harder so that a deep RL player learns more effectively?

Deep Q-Networks established that neural networks could estimate action values from game observations (Mnih et al., 2015). Dynamic difficulty adjustment (DDA) is also an established game-design idea: Hunicke (2005) argued for matching challenge to player ability. Curriculum learning suggests that the order and difficulty of training examples can affect learning (Bengio et al., 2009). Teacher-student curriculum learning makes the connection more direct by assigning a separate process to select suitable tasks for a learner (Matiisen et al., 2017). Related work has also studied learning-based difficulty selection and more extensive environment generation, including procedurally changing levels (Biemer et al., 2023; Dennis et al., 2020).

This project will not claim to invent adaptive difficulty or two-agent training. Its contribution will be a controlled study of a deliberately simple setup: one deep RL player, one interpretable Q-learning difficulty controller, and only two coupled obstacle-spacing parameters. Because fixed, hand-designed, and learned difficulty policies will be tested in the same environment, the results should show whether the added learning component provides a measurable benefit rather than merely making the game different.

## Proposed Experimentation and Implementation

**Environment and data.** I will implement a Flappy Bird-style environment in which the bird moves continuously and chooses between flap and no flap. Each episode will end upon collision. No public labeled dataset is required: training data will be generated online as the player interacts with the game. Each transition will contain the player's state, chosen action, reward, next state, and termination flag. The state will include bird height, vertical velocity, and information about the next pipe opening and its horizontal distance. Episode-level logs will record pipes cleared, duration, collision, difficulty level, and controller decisions.

**Player model.** The bird will be controlled by a DQN with a small multilayer perceptron that maps normalized state features to Q-values for the two actions. Training will use experience replay, a target network, and an exploration schedule. I will use a modest network because the game state is low-dimensional, and I will tune the reward to emphasize clearing pipes while penalizing collisions. This neural-network player is the deep-learning component of the project.

**Difficulty design.** Only pipe spacing will vary. Three presets will be defined after checking that each one is playable: Easy will use a larger vertical gap and greater horizontal spacing; Medium will use intermediate spacing; Hard will use a smaller gap and shorter horizontal spacing. Medium will serve as the reference condition. Bird speed, pipe speed, gravity, flap strength, and all other mechanics will stay fixed. The difficulty level will be selected between episodes, so pipes will not change while the bird is in flight.

| Level  | Vertical pipe opening | Horizontal pipe spacing |
|--------|-----------------------|-------------------------|
| Easy   | Wider                 | Farther apart           |
| Medium | Default/reference     | Default/reference       |
| Hard   | Narrower              | Closer together         |

**Difficulty controller.** A tabular Q-learning agent will observe a coarse summary of recent player performance, such as average pipes cleared over a window of episodes and whether that average is improving, stable, or declining. Its actions will be Easy, Medium, or Hard. Its reward will favor a calibrated, moderately challenging performance range and sustained improvement, with a small penalty for unnecessary difficulty switching. The target range will be selected in pilot runs. This objective is important: a controller rewarded only for player survival could learn to choose Easy every time.

**Baselines and experimental design.** I will compare (1) fixed Medium difficulty, (2) a rule-based policy that raises or lowers difficulty using performance thresholds, and (3) the Q-learning controller. The DQN player architecture, overall interaction budget, reward function, and evaluation procedure will be held consistent across conditions. I will train with at least three random seeds if computational resources allow and periodically evaluate the player without exploration on the same fixed Easy, Medium, and Hard test settings and preselected random seeds. Evaluating under a common setting will help separate genuine learning from an adaptive controller simply choosing easier pipes.

**Measurements.** Primary outcomes will be mean pipes cleared per evaluation episode and the proportion of episodes reaching a fixed pipe-count threshold. I will also plot training curves, compare how quickly each method reaches a specified performance level, and report variability across seeds. Controller-specific measures will include how often each difficulty is selected and how often the difficulty switches. Since smaller horizontal spacing creates more pipe encounters per unit time, survival time alone will not be treated as a fair performance metric.

## Implementation Plan and Measures of Success

1. **Game and observations.** Implement and test the game mechanics, state features, replayable random seeds, and three pipe-spacing presets. Success: all presets are playable, collisions and pipe counts are correct, and only the intended spacing changes.
2. **Deep RL player.** Train the DQN at fixed Medium difficulty and verify that its average pipes cleared improves over a random-action baseline. Save checkpoints and episode-level logs.
3. **Adaptive policies.** Add a transparent rule-based baseline and the tabular Q-learning controller. Confirm that both change difficulty only between episodes and that the learned controller updates its Q-table.
4. **Comparative evaluation.** Run the three conditions under matched budgets, evaluate all player checkpoints in common test environments, and prepare learning-curve plots and a short analysis. Success: reproducible evidence showing whether learned adaptation helps, hurts, or has no clear effect.

Team responsibilities: This is an individual project. I will handle environment development, both learning agents, experiment design, training runs, statistical summaries, visualizations, and the final report.

## Feasibility and Limitations

The project will stop at three difficulty levels in one small game. This limits the amount of tuning and computation needed while keeping the main research question testable within the course timeline. A low-dimensional DQN and a tabular controller should be feasible on a personal computer. The main risks are unstable DQN training, sparse useful feedback for the difficulty agent, and difficulty presets that are not well separated. I will address these through pilot tests, normalized observations, reward checks, a fixed-difficulty sanity baseline, and multiple seeds. The best controller reward and the exact playable spacing values are still uncertain and will require preliminary investigation. Because horizontal and vertical spacing change together, the experiment will not identify the separate effect of each parameter. Findings from a single game and an AI player also will not establish what human players find enjoyable.

## Potential Impact

If learned difficulty adjustment produces more reliable training or faster progress than the baselines, it would offer a small, reproducible example of using one agent to shape another agent's learning environment. The same idea could inform adaptive training tasks in simulation, robotics, or educational software, where the next challenge can depend on a learner's current performance. A negative or mixed result would also be useful: it would clarify when a simple threshold policy is sufficient and when a second learning agent adds complexity without clear benefit.

## References

- Hunicke, R. (2005). The case for dynamic difficulty adjustment in games. *Proceedings of the ACM SIGCHI International Conference on Advances in Computer Entertainment Technology.* https://doi.org/10.1145/1178477.1178573
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529-533. https://doi.org/10.1038/nature14236
- Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum learning. *Proceedings of ICML*, 41-48. https://doi.org/10.1145/1553374.1553380
- Matiisen, T., Oliver, A., Cohen, T., & Schulman, J. (2017). Teacher-student curriculum learning. arXiv:1707.00183. https://arxiv.org/abs/1707.00183
- Biemer, C. F., & Kearney, J. K. (2023). Dynamic difficulty adjustment via procedural level generation guided by a Markov decision process for platformers and roguelikes. *Proceedings of AIIDE.* https://ojs.aaai.org/index.php/AIIDE/article/view/27540
- Dennis, M., et al. (2020). Emergent complexity and zero-shot transfer via unsupervised environment design. arXiv:2012.02096. https://arxiv.org/abs/2012.02096
