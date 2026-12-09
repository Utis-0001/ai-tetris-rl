# AI Tetris — Stage 5.8

Stage 5.8 is the current playable game and Training Lab. Launch with `python launcher.py` (Windows: use the project virtual environment or run the launcher setup flow). Game dependencies are in `requirements.txt`; DQN also needs `requirements-dqn.txt`.

## Play

From the lobby, select **Single Player**, then **Human Player** or **AI Player**. AI Player lists completed, compatible Q-Learning and DQN models in `training_outputs`. Select one to play one game. The selected model is loaded for inference only: exploration is zero, model weights are never updated, and the game stops at game over. Press `P` to pause or resume, use the pause menu to restart, and press `-` / `+` during AI play to adjust speed. The leaderboard records qualifying AI scores under the model name; click an AI entry to inspect its algorithm, reward and saved training settings. **Two Players** remains human against human.

## Training Lab

Create a Q-Learning or DQN model, configure episodes and advanced hyperparameters, and train. The only Q policy uses legal-action masking for exploration, greedy actions and the next-state TD target. DQN uses the 449-feature board-v2 input and legal-action masking for selection and TD targets. Both use the R1 bounded placement-quality reward. The Lab retains model browsing, read-only replay, learning curves, Q-table inspection, import/export and warm-start continuation. Continuation creates a new run; it does not change the parent.

Only current models are shown for play or continuation. Incompatible old runs remain on disk but are rejected by import, loading or continuation. Current formats: Q encoder `tetris-tabular-v3` (12 fields), DQN encoder `tetris-dqn-board-v2` (449 inputs), reward `bounded-placement-quality-v3`; model variants are `Q` or `DQN`. A ZIP must also pass its manifest checks. No historical reward or encoder conversion is performed.

## Data and tests

`data/`, `training_outputs/`, `training_imports/`, and `training_exports/` are user data directories and are not included in the source release. Keep them when updating a local installation. Training Lab imports create new run directories. Model archiving is recoverable. To test: `python -m unittest discover -s tests -q`. The Stage 5.8 integration test also performs a one-episode Q training run in a temporary directory and checks archive import, read-only AI inference and leaderboard recording. DQN requires PyTorch and NumPy for training/inference.

The source release is intended for Windows acceptance before any GitHub main merge. AI-versus-AI and human-versus-AI battles are deferred.
