# V0.4.0 Stage 5.1 — Engineering notes

## Scope

Base: Stage 5 Maintenance (following Stage 4C/4D and Stage 5). GitHub access,
permissions, branches, and tags are **unchanged**. The patch alters RL training
infrastructure and UI module boundaries, not game scoring or reward rules.

## What was changed

1. DQN replay stores float32 NumPy arrays in an incremental capped deque.
2. DQN local checkpoints store network/optimizer/RNG/replay/episode rows in
   alternating integrity-checked slots, with episode-boundary resume.
3. Pygame UI navigation and drawing are separated into two modules.
4. Final artifact creation is shared by Q-Learning and DQN; teammate ZIP
   format and model loaders remain compatible.
5. Summaries include version and reward provenance for comparisons.

## Verification completed in isolated Linux environment

- 160 `unittest` cases passed, including pre-existing regressions.
- CPU DQN exact-resume regression: full run vs interrupt at episode 4 then
  resume: identical train CSV, eval CSV and all network weight tensors.
- Corrupt latest snapshot: previous SHA-verified checkpoint remains usable.
- Interruption during evaluation after completing training: export can resume.
- Q-Learning model exchange, imported ZIP checks, and previous policy tests pass.
- Actual Windows Pygame UI has **not yet been manually tested**.

## Important limitations

- Only DQN supports resume. Q-Learning's existing training remains unchanged.
- Stop is immediate: resume from the latest completed checkpoint; potentially
  repeat some episodes since the last snapshot.
- Checkpoints intentionally remain in completed run folders, so large runs
  use extra disk space. No automatic deletion in this release.
- Checkpoints are local-only, not a format for sharing with teammates.
- PyTorch CUDA training may not be exactly bitwise deterministic across GPU
  builds, unlike the local CPU regression tested here.
- UI refactor is a code-level/module-level change; target Windows rendering
  and user interaction still need manual acceptance.

## Next release candidates

- Safe storage dashboard and explicit, verified cleanup workflow.
- DQN multi-seed experiment queue and aggregated charts for team members.
- Optional Q-Learning resume if needed for long experiments.
- Further separation of UI routing/model library into smaller controllers.
