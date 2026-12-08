# ADR-004: Total training steps and first-run Launcher

Date: 2026-12-08

**Superseded:** The step-budget policy in items 1–5 was based on a misunderstanding and was removed in Stage 5.3 correction. Refer to [ADR-005](2026-12-08_episode_cap_correction.md). The Launcher changes described in item 6 remain effective. This file is retained only as historical context.

## Decisions

1. In-game Q-Learning has a **whole-experiment step budget** of 1 through **100,000 environment steps** (`total_train_steps`, default 100,000). One step means one call to `TetrisEnv.step(action)`; it is not one episode and not a replay frame.
2. The existing **3,000 steps per episode** limit remains unchanged. The separate **Training episodes** field remains an upper bound. A run completes when either bound is reached (plus its evaluation/export phase). The budget is a **maximum**, not a promise that 100,000 steps will be used.
3. For `Compare` (B0, B1, B2), one total budget is divided evenly across policies; the first policies receive any remainder. For instance, total budget 100,000 assigns 33,334 / 33,333 / 33,333. Total executed training steps cannot exceed 100,000. Each policy still has the same maximum episode count; actual total steps can be smaller when an episode limit is reached. Evaluation steps **do not count** against the training budget.
4. If a training budget is reached partway through an episode, that episode is included in the training CSV with `truncated=true` (unless the game ended naturally). The final observed transition is used for one Q update, with bootstrap allowed for artificial truncation; terminal top-out still blocks bootstrap.
5. Budget metadata is saved in `lab_config`, `train_results`, and `summary.json`. Progress displays training steps as well as episodes. Existing Q-Learning CLI experiments and DQN training keep their behavior; the new cap is specific to in-game Q-Learning.
6. The Launcher retains explicit consent for environment creation and dependency installation. On fresh setup it offers *optional* DQN packages, provides `--setup-only`, `--check` and `--verify`, and installs standard venv activation scripts. No `.bat`, admin elevation, shell commands, change to execution policy or remote GitHub changes.

## Compatibility and caution

- ADR-003 introduced `tetris-tabular-v2` (uniform X/Y five-band encoding) for **new** Q-Learning models. Legacy `tetris-tabular-v1` model JSON/ZIP remains supported. Never relabel, overwrite or merge Q-tables from different encoders.
- This change does **not** add Resume or Checkpoint. Stopping a training run will lose the unfinished run. For long trials, turn off Visual Preview and test small budgets first.
- Installation still requires a preinstalled Python interpreter and (for dependencies) internet access. `launcher.py` cannot install Python itself. A dependency installation failure should be handled by reviewing the actual terminal error, not by disabling security restrictions.
- No data under `data/` or `training_outputs/` is deleted or altered by this patch. Git branches and remote repositories remain unchanged.
