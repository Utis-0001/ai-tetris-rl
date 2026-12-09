"""Readable, read-only Q-Table inspection helpers (no pygame dependency).

For each stored state, individual action visit counts are unavailable.  A
zero-valued Q entry can therefore mean unvisited OR a learned value of zero;
UI must never label either interpretation as fact.
"""
from __future__ import annotations

from .state_encoder import PIECES, ENCODER_VERSION, LEGACY_ENCODER_VERSION, V2_ENCODER_VERSION
from .env import ACTIONS

SORT_MODES = ('magnitude', 'best', 'state')
_SORT_LABELS = {'magnitude': 'Largest |Q|', 'best': 'Highest best Q', 'state': 'State order'}


def _ranges(encoder: str):
    if encoder in (ENCODER_VERSION,V2_ENCODER_VERSION):
        return ('0-1', '2-3', '4-5', '6-7', '8+'), ('0-3', '4-7', '8-11', '12-15', '16+')
    if encoder == LEGACY_ENCODER_VERSION:
        return ('0', '1-2', '3-4', '5-6', '7+'), ('0-6', '7-13', '14+')
    raise ValueError('Unsupported Q-Table state encoder')


def readable_state(state: tuple[int, ...], encoder: str) -> dict[str, str]:
    """Decode every stored state field without claiming exact board geometry."""
    from .state_encoder import valid_state
    if not valid_state(state, version=encoder):
        raise ValueError('Invalid Q-Table state')
    xb, yb = _ranges(encoder)
    p, x, y, rot, holes, height, maximum, bump, hold = state[:9]
    result = {
        'piece': PIECES[p], 'x': xb[x], 'y': yb[y],
        'rotation': f'{rot * 90} deg',
        'holes': ('0', '1-3', '4+')[holes],
        'height': ('0-19', '20-44', '45-79', '80+')[height],
        'maximum': ('0-7', '8-14', '15+')[maximum],
        'bumpiness': ('0-6', '7-15', '16+')[bump],
        'hold': 'Used' if hold else 'Ready',
    }
    if encoder == ENCODER_VERSION:
        result.update(x_offset=str(state[9]),valley=xb[state[10]],lock_phase=('Air','Ground','Near lock')[state[11]])
    return result


def best_actions(values: tuple[float, ...]) -> tuple[str, ...]:
    if len(values) != len(ACTIONS):
        raise ValueError('Q-Table row must include eight Q-values')
    maximum = max(values)
    return tuple(name for name, val in zip(ACTIONS, values) if val == maximum)


def choose_rows(rows, *, piece: int | None, sort: str, nonzero_only: bool):
    """Return selected references in a new list, leaving the model data alone."""
    if piece is not None and not 0 <= piece < len(PIECES):
        raise ValueError('Unknown piece filter')
    if sort not in SORT_MODES:
        raise ValueError('Unknown sort mode')
    chosen = [(s, v) for s, v in rows
              if (piece is None or s[0] == piece)
              and (not nonzero_only or any(q != 0.0 for q in v))]
    if sort == 'magnitude':
        chosen.sort(key=lambda row: max(abs(q) for q in row[1]), reverse=True)
    elif sort == 'best':
        chosen.sort(key=lambda row: max(row[1]), reverse=True)
    return chosen


def state_statistics(rows) -> dict[str, int]:
    """Count saved states with nonzero entries; NOT training-visit frequency."""
    return {
        'nonzero_states': sum(any(q != 0.0 for q in vals) for _, vals in rows),
        'all_zero_states': sum(all(q == 0.0 for q in vals) for _, vals in rows),
    }


def q_text(value: float) -> str:
    """Avoid converting small meaningful Q-values to misleading 0.00."""
    if value == 0:
        return '0'
    if abs(value) < 0.0001:
        return f'{value:+.2e}'
    return f'{value:+.4f}'


def sort_label(sort: str) -> str:
    return _SORT_LABELS[sort]

# A matrix is a *slice* of the 9-dimensional table.  All state features other
# than X are held fixed, so cells never average incompatible board conditions.
ACTION_GROUPS = (
    ('Movement', ('left', 'noop', 'right')),
    ('Placement', ('cw', 'ccw', 'down')),
    ('Commit', ('drop', 'hold')),
)


def state_slices(rows, *, piece: int | None = None, sort: str = 'magnitude',
                 nonzero_only: bool = False):
    """Build (context, {x_band: (state, Q-values)}) groups without changing rows.

    A context fixes piece, Y band, rotation, holes, total height, max height,
    bumpiness and hold status.  Missing X positions are None/unknown, NOT zero.
    """
    if sort not in SORT_MODES or (piece is not None and (type(piece) is not int or not 0 <= piece < len(PIECES))):
        raise ValueError('Invalid Q-Table matrix filter')
    grouped = {}
    for state, values in rows:
        if piece is not None and state[0] != piece:
            continue
        if nonzero_only and not any(value != 0.0 for value in values):
            continue
        key = state[:1] + state[2:]
        grouped.setdefault(key, {})[state[1]] = (state, values)
    result = list(grouped.items())
    if sort == 'magnitude':
        result.sort(key=lambda item: max(abs(v) for _, values in item[1].values() for v in values), reverse=True)
    elif sort == 'best':
        result.sort(key=lambda item: max(v for _, values in item[1].values() for v in values), reverse=True)
    else:
        result.sort(key=lambda item: item[0])
    return result


def heatmap_scale(xrows) -> float:
    """Return the largest |Q| among all saved X rows in one matrix slice.

    A row has the shape ``x_band: (state, eight_action_q_values)``.
    Missing X bands are omitted; zero Q-values are valid and not missing.
    """
    return max((abs(value) for _state, values in xrows.values()
                for value in values), default=1.0)


def heatmap_color(q: float, *, scale: float = 1.0) -> tuple[int, int, int]:
    """Diverging colors: red < 0, neutral zero, green > 0; magnitude controls intensity."""
    import math
    if not math.isfinite(q) or not math.isfinite(scale) or scale < 0:
        raise ValueError('Invalid Q-value for heatmap')
    base = (48, 58, 73)
    if q == 0.0:
        return base
    target = (81, 178, 127) if q > 0 else (206, 101, 114)
    weight = 0.26 + 0.74 * min(1.0, abs(q) / max(scale, 1e-12))
    return tuple(round(b * (1 - weight) + t * weight) for b, t in zip(base, target))
