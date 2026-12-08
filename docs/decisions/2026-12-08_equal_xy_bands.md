# ADR-003: Equal X/Y spatial bands for new Q-Learning models

Date: 2026-12-08

Decision: New tabular Q-Learning runs use `tetris-tabular-v2`, with five equally spaced X bands and five equally spaced Y bands.

| Band | X origin coordinate | Y origin coordinate |
| --- | --- | --- |
| 0 | x <= 1 | y <= 3 |
| 1 | 2-3 | 4-7 |
| 2 | 4-5 | 8-11 |
| 3 | 6-7 | 12-15 |
| 4 | x >= 8 | y >= 16 |

These are **active-piece origin coordinates**, not the bounding box of occupied cells. Negative spawn coordinates are assigned to band 0. There is no change to game physics, rewards, actions or DQN input.

Compatibility:
- Existing Q-Learning JSON and Lab ZIP models tagged `tetris-tabular-v1` remain readable and are evaluated/replayed using the *original* x/y thresholds.
- New Q-Learning training and output default to `tetris-tabular-v2`. Never relabel or merge v1 and v2 Q-table entries; their state keys do not have identical meaning.
- The 9-component state tuple is retained; its Y component increases from 3 to 5 possible values. Theoretical key combinations increase from 90,720 to 151,200, before accounting for unreachable states; the Q-Table remains sparse and subject to its safety limit.
- Stage 3/4 historical experimental baselines must retain their original encoder/version information. Results from a new training run should be compared under fixed seeds/rewards and recorded as a *different encoder experiment*.

No changes to GitHub branches, private data, or previously exported model files are made by this patch.
