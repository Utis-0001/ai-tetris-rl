"""Lossy, bounded discrete state encoder for the first tabular Q-Learning agent.

This is intentionally *not* a full Markov representation: next/hold piece,
exact heights, gravity/lock timers and board occupancy are omitted.  It is a
small experimental baseline, not a promise that Q-Learning can master Tetris.
Do not silently change the encoder: existing saved Q-Tables would be invalid.
"""

from __future__ import annotations

from collections.abc import Mapping

from pieces import SHAPES

ENCODER_VERSION = "tetris-tabular-v1"
PIECES = tuple(SHAPES)
STATE_FIELDS = (
    "piece", "x_band", "y_band", "rotation", "holes_band",
    "aggregate_height_band", "max_height_band", "bumpiness_band", "hold_used",
)
STATE_LIMITS = (len(PIECES), 5, 3, 4, 3, 4, 3, 3, 2)


def _band(value: int, cutoffs: tuple[int, ...]) -> int:
    """Return index of the first strictly greater cutoff, capped at final band."""
    return sum(value >= limit for limit in cutoffs)


def encode_state(observation: Mapping) -> tuple[int, ...]:
    """Convert a Stage 2 observation to an immutable discrete state key.

    Board features come from the *locked* board, not the active falling piece.
    Values are intentionally coarse so revisiting states is feasible.
    """
    kind = observation["piece"]
    if kind not in PIECES:
        raise ValueError(f"Unknown Tetris piece: {kind!r}")
    x, y, rotation = (observation[key] for key in ("x", "y", "rotation"))
    feature_keys = ("holes", "aggregate_height", "max_height", "bumpiness")
    features = [observation[key] for key in feature_keys]
    numeric = [x, y, rotation, *features]
    if any(isinstance(value, bool) or not isinstance(value, int) for value in numeric):
        raise ValueError("Tetris positional and board features must be integers")
    if y < -4 or not (0 <= rotation <= 3) or any(value < 0 for value in features):
        raise ValueError("Invalid Tetris observation values")
    if not isinstance(observation["hold_used"], bool):
        raise ValueError("hold_used must be boolean")
    state = (
        PIECES.index(kind),
        _band(x, (1, 3, 5, 7)),
        _band(y, (7, 14)),
        rotation,
        _band(features[0], (1, 4)),
        _band(features[1], (20, 45, 80)),
        _band(features[2], (8, 15)),
        _band(features[3], (7, 16)),
        int(observation["hold_used"]),
    )
    if not valid_state(state):
        raise AssertionError("Encoder returned an invalid discrete state")
    return state


def valid_state(state: object) -> bool:
    return (
        isinstance(state, (tuple, list))
        and len(state) == len(STATE_LIMITS)
        and all(type(v) is int and 0 <= v < limit for v, limit in zip(state, STATE_LIMITS))
    )
