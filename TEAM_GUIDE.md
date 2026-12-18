# Team guide — Stage 5.9.5

## Run and verify

1. Keep a backup of local `data/` and `training_outputs/`. The source ZIP does not contain either directory.
2. Create/use the project Python environment, then run `python launcher.py`. For DQN, run `python launcher.py --install-dqn --setup-only` and consent. Windows uses the pinned CPU build in `requirements-dqn-windows.txt` in addition to common dependencies; existing complete installations are not silently changed. See README for manual repair.
3. Run `python -m unittest discover -s tests -q`.
4. In Training Lab, make a short Q or DQN run. Verify its result ZIP, replay, analytics, export and continuation. In Single Player > AI Player, select the model and finish one game to check its leaderboard entry.

## Module responsibilities

- `main.py`: lobby, human and AI single game screens, human battle, scores and settings.
- `single_ai.py`: read-only model discovery, validation and single-game inference.
- `game.py`, `board.py`, `pieces.py`, `piece_randomizer.py`: game rules and observations.
- `rl/env.py`, `rl/state_encoder.py`, `rl/q_learning.py`, `rl/dqn.py`: current R4 environment, encoders and agents.
- `rl/q_training.py`, `rl/dqn_lab.py`, `rl/training_lab_worker.py`: training/evaluation and artifact publication.
- `rl/lab_archives.py`, `rl/continued_training.py`, `rl/lab_analytics.py`: model import/export, warm-start and analysis.
- `training_lab_ui.py`, `training_lab_views.py`, `training_analytics_views.py`: Lab navigation and display.
- `storage.py`, `data_manager.py`: settings, scores and safe data writes.

Only R4, Q v4/13 fields and DQN v3/453 inputs are supported. Historical results stay in user data but cannot run or continue. Do not merge this version into GitHub main before Windows acceptance.

Stage 5.9.1 raises training episodes and Q-table states to 1,000,000, and aligns model, archive, continuation and analytics size guards. For a million-episode run use non-overlapping evaluation seeds (e.g. 2,000,000), disable training preview for speed, and check available memory and disk space. R1/R2/R3 archives are preserved but no longer executable with R4; no checkpoint/resume feature was added.

For the R4 comparison, use fresh Q10 (same settings as Q9: 30,000 episodes, decay 21,000, gamma .999) and D10 (same as D8: 10,000 episodes, decay 7,000, gamma .995, buffer 10,000), with 1,000 held-out evaluation episodes each. The only RL mechanism change is the -6 true-top-out cost. The Windows CPU dependency pin also changes the runtime versus D8 (2.15.0); record actual versions and repeat R3 with the same runtime for a controlled comparison. Do not interpret the fixed-policy audit as a trained result.

### Exploration schedule default

For new Q-Learning and DQN runs, leave Epsilon decay blank (displayed as `Auto: N`) to use 70% of the training episodes, rounded up to a whole episode. Enter a positive integer to override it; clearing that field restores automatic mode. Exported settings store the resolved integer, so old runs and explicit decay values remain reproducible. For continuation, the existing equal start/end epsilon is unchanged. The Q-Learning CLI also uses this default unless `--epsilon-decay-episodes` is supplied.

## Stage 5.9.5: extended experimental budgets

Training Lab now permits 10,000,000 training episodes per run, and an editable 1–100,000 steps per episode (default 100,000) for training and final evaluation. Keep the same chosen cap across the four follow-up models; compare original 3,000-step results separately. Current R4 weights and other hyperparameters are unchanged. Training and evaluation seed ranges must be disjoint; 20,000,000 is one valid evaluation seed for a 10,000,000-episode run starting at 42. Q-table, replay, model, CSV and archive byte guards remain unchanged; the input ceiling is not a guarantee that extreme runs fit memory or the exchange format.
