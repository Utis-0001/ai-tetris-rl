# Team guide — Stage 5.8

## Run and verify

1. Keep a backup of local `data/` and `training_outputs/`. The source ZIP does not contain either directory.
2. Create/use the project Python environment, then run `python launcher.py`. Install DQN dependencies from `requirements-dqn.txt` if training or playing DQN models.
3. Run `python -m unittest discover -s tests -q`.
4. In Training Lab, make a short Q or DQN run. Verify its result ZIP, replay, analytics, export and continuation. In Single Player > AI Player, select the model and finish one game to check its leaderboard entry.

## Module responsibilities

- `main.py`: lobby, human and AI single game screens, human battle, scores and settings.
- `single_ai.py`: read-only model discovery, validation and single-game inference.
- `game.py`, `board.py`, `pieces.py`, `piece_randomizer.py`: game rules and observations.
- `rl/env.py`, `rl/state_encoder.py`, `rl/q_learning.py`, `rl/dqn.py`: current R1 environment, encoders and agents.
- `rl/q_training.py`, `rl/dqn_lab.py`, `rl/training_lab_worker.py`: training/evaluation and artifact publication.
- `rl/lab_archives.py`, `rl/continued_training.py`, `rl/lab_analytics.py`: model import/export, warm-start and analysis.
- `training_lab_ui.py`, `training_lab_views.py`, `training_analytics_views.py`: Lab navigation and display.
- `storage.py`, `data_manager.py`: settings, scores and safe data writes.

Only R1, Q v3/12 fields and DQN v2/449 inputs are supported. Historical results stay in user data but cannot run or continue. Do not merge this version into GitHub main before Windows acceptance.
