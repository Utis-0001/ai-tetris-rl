# ADR-008 — Q-Table heatmap and training from a completed model

Date: 2026-12-08
Scope: AI Tetris V0.4.0 Stage 5.6.2

## Decision

1. The Q-Table view is a **state-by-action heatmap**, matching the requested
   matrix metaphor. Each row represents one of the five X bands; columns
   represent an action group: movement (Left, Stay, Right), rotation/descent
   (CW, CCW, Soft Down), or placement (Hard Drop, Hold). Colored cells show
   exact saved Q-values; green is positive, red is negative and gray is zero.
   A missing state is labeled **not saved**, never silently assigned Q=0.
2. The eight *other* state fields (piece, Y band, rotation, holes, aggregate
   height, max height, bumpiness, hold-used flag) remain fixed within a
   matrix. Users select contexts and filters. **No averaging over unrelated
   board states** is performed. The matrix cannot reconstruct the full board.
3. A finished Q-Learning model can receive additional Episodes by loading
   its actual Q-Table, preserving existing values and updating it further.
   A finished DQN model can receive additional Episodes by starting from
   its saved neural weights, but uses a fresh optimizer, replay memory and
   random stream. Neither mechanism is an interrupted-run checkpoint Resume.
4. Continued training is a **new run/version** with a unique run ID and
   `summary.json.continuation` lineage (parent model SHA-256, previous/additional/
   cumulative episode counts). The previous run, ZIP and training CSV stay
   untouched. The new ZIP remains compatible with `ai-tetris-lab-results-v1`.
5. New episodes are counted in the GUI as *additional* training; the exported
   new CSV covers the new training session, with episode numbers offset by
   the previous cumulative count. Earlier session CSVs remain in their
   respective run folders; they are not overwritten or merged into one CSV.

## Caveats

- Old and new Reward, State Encoder and piece distribution settings are
  inherited from the parent during continued training. This preserves
  experiment meaning and does not silently convert a v1 Q-Table to v2.
- The new configuration may change tunable hyperparameters. Parent model
  integrity, supported algorithm and policy, model name and lineage are
  validated before loading. Import only trusted model ZIPs.
- `Delete Model` still means recoverable archival. No training output,
  pending run or previous model is automatically purged.
- In case of interruption, the newly started training remains incomplete.
  This intentionally does **not** reintroduce Checkpoint/Resume (ADR-002).
