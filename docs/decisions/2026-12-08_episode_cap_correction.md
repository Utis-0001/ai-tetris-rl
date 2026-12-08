# ADR-005: Training episodes cap correction (supersedes step budget)

Date: 2026-12-08

## Decision

The user requested increasing the **Training episodes** setting from 10,000 to **100,000 episodes**, not limiting the whole experiment to 100,000 environment actions. The Stage 5.3 `Total training steps` setting was added by mistake and is withdrawn.

- Q-Learning and DQN `Training episodes` now accept 1 through 100,000 inclusive.
- The per-episode environment safety limit (`max_steps=3000`) is unchanged.
- `Compare` runs B0, B1 and B2 each for the configured number of episodes, not a shared action budget.
- The additional `Total training steps` field, step-limit checks, step-budget progress indicator, and budget metadata are removed from new training runs.
- Evaluation episode limits, reward, DQN state, Q-Learning v1/v2 state compatibility, Launcher improvements and existing completed model archives are unchanged.
- Long runs may require substantial compute/disk space and cannot resume after interruption, consistent with the user's prior decision to remove Resume.

## Compatibility and safety

Previously saved Stage 5.3 model ZIPs and summaries remain read-only historical records. Existing `total_train_steps` metadata in those files is not reinterpreted as episodes. No files under `data/`, `training_outputs/`, or Git repositories are deleted or rewritten as part of this correction.
