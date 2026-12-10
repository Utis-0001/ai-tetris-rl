# AI Tetris — Stage 5.9.2

Stage 5.9.2 is the current playable game and Training Lab. Launch with `python launcher.py` (Windows: use the project virtual environment or run the launcher setup flow). Game dependencies are in `requirements.txt`; DQN also needs `requirements-dqn.txt`.

## Play

From the lobby, select **Single Player**, then **Human Player** or **AI Player**. AI Player lists completed, compatible Q-Learning and DQN models in `training_outputs`. Select one to play one game. The selected model is loaded for inference only: exploration is zero, model weights are never updated, and the game stops at game over. Press `P` to pause or resume, use the pause menu to restart, and press `-` / `+` during AI play to adjust speed. The leaderboard records qualifying AI scores under the model name; click an AI entry to inspect its algorithm, reward and saved training settings. **Two Players** remains human against human.

## Training Lab

Create a Q-Learning or DQN model, configure episodes and advanced hyperparameters, and train. The only Q policy uses legal-action masking for exploration, greedy actions and the next-state TD target. DQN uses the 453-feature board-v3 input and legal-action masking for selection and TD targets. Both use the R3 reward (R2 potential-based shaping plus local cycle/idle costs, no fixed lock bonus). The Lab retains model browsing, read-only replay, learning curves, Q-table inspection, import/export and warm-start continuation. Continuation creates a new run; it does not change the parent.

Only current models are shown for play or continuation. Incompatible old runs remain on disk but are rejected by import, loading or continuation. Current formats: Q encoder `tetris-tabular-v4` (13 fields), DQN encoder `tetris-dqn-board-v3` (453 inputs), reward `potential-line-clear-efficiency-v5`; model variants are `Q` or `DQN`. A ZIP must also pass its manifest checks. No historical reward or encoder conversion is performed.

## Data and tests

`data/`, `training_outputs/`, `training_imports/`, and `training_exports/` are user data directories and are not included in the source release. Keep them when updating a local installation. Training Lab imports create new run directories. Model archiving is recoverable. To test: `python -m unittest discover -s tests -q`. The Stage 5.9 integration test also performs a one-episode Q training run in a temporary directory and checks archive import, read-only AI inference and leaderboard recording. DQN requires PyTorch and NumPy for training/inference.

The source release is intended for Windows acceptance before any GitHub main merge. AI-versus-AI and human-versus-AI battles are deferred.

## R3 reward details

The task rewards line clears (10/30/50/80), charges -0.002 per step and -0.05 for invalid actions, and has no fixed lock bonus. Potential shaping is `gamma * Phi(next) - Phi(current)`, including non-locking transitions, with zero true-terminal potential and bootstrap-preserving truncation. The runtime metadata and model files record the reward version and gamma. See [Stage 5.9 design and audit](docs/decisions/2026-12-09_rl_stage59.md). R3 additionally charges -0.02 for horizontal/rotation actions that revisit one of the last five active-piece geometric poses since downward progress, and -0.004 for noop without downward progress or a lock. The risk bits are visible in Q and DQN observations, but are not a full history. See [Stage 5.9.2 design and audit](docs/decisions/2026-12-10_rl_stage592.md). Raw reward is not directly comparable to R1/R2; inspect lines, operation counts and discounted efficiency. Train new R3 models; old R2 and R1 weights are incompatible. No periodic evaluation has been added.

## Stage 5.9.1 long-run capacity

Training episodes in the GUI and backend: 1–1,000,000 per Q or DQN run. Q-table: at most 1,000,000 distinct stored states (no silent eviction); Q JSON limit 256 MiB; per-CSV limit 256 MiB; ZIP compressed and aggregate uncompressed limits 600 MiB each. The 1,000 evaluation-episode and 3,000 steps-per-game GUI limits, DQN replay-buffer limit and eight primitive actions are unchanged in Stage 5.9.2. R2 model files remain on disk but are incompatible with the new encoder/reward. Do not treat these caps as a performance guarantee: RAM/disk/time are hardware-dependent. For long experiments set a disjoint evaluation seed (e.g. 2,000,000 for training seed 42 and 1,000,000 episodes). Stopped/failed runs are not resumable; no checkpoint mechanism is added.
