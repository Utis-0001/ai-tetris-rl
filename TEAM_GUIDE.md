# Team guide — Stage 5.9.2

## Run and verify

1. Keep a backup of local `data/` and `training_outputs/`. The source ZIP does not contain either directory.
2. Create/use the project Python environment, then run `python launcher.py`. Install DQN dependencies from `requirements-dqn.txt` if training or playing DQN models.
3. Run `python -m unittest discover -s tests -q`.
4. In Training Lab, make a short Q or DQN run. Verify its result ZIP, replay, analytics, export and continuation. In Single Player > AI Player, select the model and finish one game to check its leaderboard entry.

## Module responsibilities

- `main.py`: lobby, human and AI single game screens, human battle, scores and settings.
- `single_ai.py`: read-only model discovery, validation and single-game inference.
- `game.py`, `board.py`, `pieces.py`, `piece_randomizer.py`: game rules and observations.
- `rl/env.py`, `rl/state_encoder.py`, `rl/q_learning.py`, `rl/dqn.py`: current R3 environment, encoders and agents.
- `rl/q_training.py`, `rl/dqn_lab.py`, `rl/training_lab_worker.py`: training/evaluation and artifact publication.
- `rl/lab_archives.py`, `rl/continued_training.py`, `rl/lab_analytics.py`: model import/export, warm-start and analysis.
- `training_lab_ui.py`, `training_lab_views.py`, `training_analytics_views.py`: Lab navigation and display.
- `storage.py`, `data_manager.py`: settings, scores and safe data writes.

Only R3, Q v4/13 fields and DQN v3/453 inputs are supported. Historical results stay in user data but cannot run or continue. Do not merge this version into GitHub main before Windows acceptance.

Stage 5.9.1 raises training episodes and Q-table states to 1,000,000, and aligns model, archive, continuation and analytics size guards. For a million-episode run use non-overlapping evaluation seeds (e.g. 2,000,000), disable training preview for speed, and check available memory and disk space. R2 archives are preserved but no longer executable with R3; no checkpoint/resume feature was added.

For the first R3 comparison, keep Q7 settings (gamma .999) and D6 settings (gamma .995) respectively, use fresh models, 10,000 training and 1,000 held-out evaluation episodes. Do not interpret the fixed-policy audit as a trained result.
