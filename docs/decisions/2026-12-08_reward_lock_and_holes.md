# ADR-007 — Stage 5.5: lock reward and newly created holes

Date: 2026-12-08

Decision: Keep the existing step, invalid-action, line-clear and top-out rewards; add **+0.5 per successfully locked piece** and **−0.2 per newly created hole**. The count is `max(0, holes_after - holes_before)` on each action step, after any line clears. This is the change in total board holes, not every existing hole and not an attempt to identify individual cells. If holes disappear during a clear, the reward does not include a bonus.

This must never change the player's game score, only the RL reward. Gravity-triggered locks and hard-drop locks both qualify; moving/rotating/soft-dropping without locking does not. The reward version is `lock-and-new-holes-v2`. Models saved before Stage 5.5 use `line-clear-only-v1`; replay respects that version. New experimental reward totals cannot be compared directly with old reward totals; compare game score, cleared lines, holes and survival on held-out seeds.

Risk: +0.5 per piece could incentivize quick dropping even when stacking badly. It is an experimental reward shaping hypothesis, not evidence of improved play. Future ablations should compare the old and new scheme without simultaneously changing seed, encoder or piece generator. This Stage 5.5 patch changes reward only; Stages 5.3/5.4 separately change encoder/episode cap and piece distribution.
