# ADR-006 — Versioned piece randomizer with soft repetition penalties

Date: 2026-12-08  
Status: accepted for Stage 5.4 local verification

## Why

The Stage 1–5.3 generator used independent uniform sampling with replacement.
Long same-piece streaks and repeating short combinations are statistically
possible and were noticeably distracting to the player. The project explicitly
does not want a strict seven-bag system; duplicates and absent types remain
valid outcomes.

## Decision

- `history-weighted-v2` is the new default for both human games and RL.
- Each of the seven types remains possible on every draw (strictly positive
  weight). Weights are lower for frequency within the last eight draws, for
  immediate repeats, for sustained repeats, and for two/three/four-piece
  periodic repetitions. This is soft weighting, **not a hard prohibition**.
- No seven-bag, forced-shape insertion, guaranteed coverage, or dependence on
  wall clock time. A seed deterministically reproduces the same draws.
- `uniform-v1` preserves the original exact seeded `random.Random.choice`
  sequence. Saved Training Lab runs without the version field replay as v1.
- New Training Lab result summaries record
  `runtime.piece_randomizer = "history-weighted-v2"`.

## Research and compatibility

Changed piece distribution means a change to the RL environment even when
Reward, State Encoder and training parameters stay identical. Do not compare
new numbers to Stage 3–5.3 numbers as though the environment was identical.
To rerun an old distribution in code, use
`TetrisEnv(seed=42, piece_randomizer="uniform-v1")` or
`Game(42, piece_randomizer="uniform-v1")`. Saved models and player data
are never rewritten or deleted by this feature.

## Verification

Unit tests cover repeatability, legacy seeded results, preview/versus parity,
no 7-bag guarantees, soft penalties, and metadata-based replay selection.
Run `python -m unittest discover -s tests -q` after applying the patch.
