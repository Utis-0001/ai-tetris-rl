"""Current 13-field discrete state encoder for tabular Q-Learning."""

from __future__ import annotations

from collections.abc import Mapping

from pieces import SHAPES
from game import CYCLE_ACTIONS

ENCODER_VERSION = "tetris-tabular-v4"
SUPPORTED_ENCODERS = (ENCODER_VERSION,)
PIECES = tuple(SHAPES)
BASE_STATE_FIELDS = (
    "piece", "x_band", "y_band", "rotation", "holes_band",
    "aggregate_height_band", "max_height_band", "bumpiness_band", "hold_used",
)
STATE_FIELDS = BASE_STATE_FIELDS + ("x_offset", "valley_band", "lock_phase", "cycle_risk_bits")
STATE_LIMITS = (len(PIECES), 5, 5, 4, 3, 4, 3, 3, 2, 2, 5, 3, 16)


def fields_for_encoder(version):
    if version not in SUPPORTED_ENCODERS:
        raise ValueError('Unknown encoder')
    return STATE_FIELDS


def _band(value: int, cutoffs: tuple[int, ...]) -> int:
    """Return index of the first strictly greater cutoff, capped at final band."""
    return sum(value >= limit for limit in cutoffs)


def encode_state(observation: Mapping, *, version: str = ENCODER_VERSION) -> tuple[int, ...]:
    """Convert a Stage 2 observation to an immutable discrete state key.

    Board features come from the *locked* board, not the active falling piece.
    Values are intentionally coarse so revisiting states is feasible.
    """
    if version not in SUPPORTED_ENCODERS:
        raise ValueError("Unknown Tetris state encoder version")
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
        _band(x, (2, 4, 6, 8)),
        _band(y, (4, 8, 12, 16)),
        rotation,
        _band(features[0], (1, 4)),
        _band(features[1], (20, 45, 80)),
        _band(features[2], (8, 15)),
        _band(features[3], (7, 16)),
        int(observation["hold_used"]),
    )
    board = observation['board']
    heights = [next((len(board)-y for y,row in enumerate(board) if row[c] is not None),0) for c in range(10)]
    valley = min(range(5), key=lambda k:(heights[2*k]+heights[2*k+1],abs(k-2),k))
    phase = 0 if not observation['grounded'] else (2 if observation['lock_elapsed'] >= .3 or observation['lock_resets'] >= 15 else 1)
    state += (max(0,min(9,x))%2,valley,phase)
    state += (sum(1 << i for i, a in enumerate(CYCLE_ACTIONS) if a in observation['cycle_risk']),)
    if not valid_state(state, version=version):
        raise AssertionError("Encoder returned an invalid discrete state")
    return state


def valid_state(state: object, *, version: str = ENCODER_VERSION) -> bool:
    if version not in SUPPORTED_ENCODERS:
        return False
    limits = STATE_LIMITS
    return (
        isinstance(state, (tuple, list))
        and len(state) == len(limits)
        and all(type(v) is int and 0 <= v < limit for v, limit in zip(state, limits))
    )
