# ADR-008 — Readable Q-Table inspection (Stage 5.6.1)

Date: 2026-12-08

## Decision

Keep Q-Table inspection in the current Pygame Training Lab. Replace the old
raw tuple browser with a state list with human-readable encoder bands and a
selected-state action-value bar chart (eight signed Q-values).

The new panel includes a signed-value distribution across ALL stored Q entries,
direct seven-piece filters, nonzero-value filtering, and three sort orders:
largest absolute Q-value, highest best-action Q-value, and state tuple order.
The default view shows only states with at least one nonzero Q-value and sorts
by largest absolute magnitude. Users can turn off the filter at any time.

Legacy v1 and v2 encoder states are decoded using their respective band
boundaries. All model loading is read-only and delegates to the existing
validated `load_qtable`; exporting CSV remains an explicit user action.

## Scientific interpretation

A Q-value is an estimate of discounted return for a state-action pair, **not**
the number of times an action was selected or a probability of success.
A zero Q-value might be the initial value OR a learned value of zero; the
existing model schema has no per-state-action visitation counters, so the UI
cannot claim which is true. An all-zero row produces an eight-way tie, not a
unique recommended action. Within the detail panel, Q-value bars use a
per-state symmetric scale around zero, so lengths may not be compared across
different selected states. The original CSV and model JSON stay unchanged.

## Scope

Only analytics display/navigation, pure read-only state presentation helpers,
tests and docs. No changes to Reward, State Encoder, model schema, randomizer,
training, exporter, ZIP contents or GitHub settings.
