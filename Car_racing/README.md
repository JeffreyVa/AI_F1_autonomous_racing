# AI_F1_autonomous_racing
Multi-agent reinforcement learning system for Formula 1 racing, where autonomous cars learn to balance speed, safety, and competitive interactions

## PPO agent for CarRacing-v3

| File | Purpose |
|---|---|
| `racing_env.py` | Environment wrappers (action space, action repeat, preprocessing, reward shaping) |
| `train_ppo.py` | Trains the PPO agent and records progress |
| `plot_progress.py` | Draws the learning curve for a run |
| `watch_agent.py` | Watches or records the agent, or scores every checkpoint |

```bash
python train_ppo.py                                # 3M steps (~4-5 h on a 22-core CPU)
python plot_progress.py                            # refresh learning_curve.png for the latest run
python watch_agent.py                              # watch the best model drive
python watch_agent.py --all-checkpoints --record   # video + score at every training stage
```

### Design choices
* **Actions:** the game's `[steer, gas, brake]` is replaced by `[steer, accel]`. Positive accel means gas and negative accel means brake (capped at 0.8 so the wheels don't lock). The agent can never press gas and brake at once.
* **Each action is held for 2 frames.** This halves the number of decisions per lap, which makes learning easier.
* **Observations:** grayscale, 64x64, with the last 4 frames stacked so the agent can see speed and direction. A CNN policy reads them.
* **Reward:** the game gives +1000/N per new tile and −0.1 per frame. Training only adds a −0.2 penalty while all four wheels are on grass, and ends the episode after 80 decisions with no new tile. The **true game score** is always logged separately, and evaluation uses the unmodified game.
* **PPO settings:** gSDE exploration (smooth, correlated steering noise), reward normalization, a learning rate of 1e-4 decayed linearly, 16 parallel environments, and 4096 steps collected per update.

### Recorded progress (`runs/<run>/`)
* `train_episodes.csv`: true score of every training episode.
* `eval_scores.csv`: every 50k steps, the deterministic policy is scored on the same 10 tracks.
* `learning_curve.png`: plot of both, refreshed after every evaluation.
* `checkpoints/`: a snapshot every 250k steps, starting from the untrained policy at step 0.
* `best_model.zip`, `final_model.zip`.
