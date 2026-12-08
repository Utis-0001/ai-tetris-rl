# ADR-008: Read-only, in-game model analytics

Date: 2026-12-08

## Decision

Keep the Training Lab inside the original Pygame game window. Add an
"Analytics" action to completed-model details, covering episode curves,
held-out evaluation action frequencies, Q-Learning Q-Table inspection, and
run metadata. Use the *existing* Stage 5.5 CSV/JSON data as the source of
truth; do not modify the learning loop or exchange ZIP contract.

## Ground truth and limitations

- Curves are derived from recorded per-episode CSV rows. For large runs,
  on-screen bucket means are plotted with source-file summaries; no rows are
  edited or discarded from source CSVs.
- Action percentages come from the evaluation-stage `action_counts.csv` file.
  They are NOT training-time action distribution estimates.
- Only saved Q-Learning `.json` files contain a sparse Q-Table. The viewer
  displays the number of *stored states*, not every theoretically possible
  state. Zero values include unupdated action slots. DQN uses `.pt` weights
  instead of a table.
- The `training_exports/` Q-Table CSV is a new, user-requested derivative
  file and is never added to an existing ZIP or model. Files are created
  with unique names, not overwritten.
- Analytics is bounded and read-only except for explicit optional CSV export.
  Source model/CSV files, reward, RNG, environment and game logic are unchanged.
- Archived/imported models remain usable. Older results missing some metrics
  should display a clear message instead of being silently substituted.

## Compatibility

No new dependencies, changes to GitHub policy, model/schema migrations,
changes to Randomizer, State Encoder, Reward or Training Episodes limit.
Stage 5.5 is required as the input baseline (including TrainingWorker HOTFIX).
Keep the prior Stage 3 Q-Learning and Stage 4A diagnostic baselines intact.
