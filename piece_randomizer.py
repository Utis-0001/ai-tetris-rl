"""Seeded, versioned Tetris piece generator shared by human and RL modes.

No 7-bag guarantee: repeats and missing types remain possible.  The current
algorithm softly penalizes recent repetitions and short periodic loops.
Legacy exact-uniform draws remain available for historical experiment replay.
"""
from __future__ import annotations

import random
from pieces import SHAPES

LEGACY_RANDOMIZER = 'uniform-v1'
DEFAULT_RANDOMIZER = 'history-weighted-v2'
SUPPORTED_RANDOMIZERS = (LEGACY_RANDOMIZER, DEFAULT_RANDOMIZER)
PIECES = tuple(SHAPES)


class PieceRandomizer:
    def __init__(self, rng: random.Random, *, version: str = DEFAULT_RANDOMIZER):
        if version not in SUPPORTED_RANDOMIZERS:
            raise ValueError(f'Unsupported piece randomizer version: {version!r}')
        self.rng = rng
        self.version = version
        self.history: list[str] = []

    def draw(self) -> str:
        if self.version == LEGACY_RANDOMIZER:
            # Keep precisely the same RNG calls and probability distribution
            # as the Stage 1-5.3 game, for old seeded experiment comparisons.
            kind = self.rng.choice(PIECES)
        else:
            recent = self.history
            weights = []
            for kind in PIECES:
                # Favor variety without creating a deterministic bag.
                weight = 0.70 ** recent[-8:].count(kind)
                if recent and kind == recent[-1]:
                    weight *= 0.30
                    if len(recent) >= 2 and kind == recent[-2]:
                        weight *= 0.12
                # Detect a completed periodic loop and make continuing it
                # less likely (ABAB, ABCABC, AABBAABB, etc.).
                for period in (2, 3, 4):
                    if (len(recent) >= 2 * period
                            and recent[-2 * period:-period] == recent[-period:]
                            and kind == recent[-period]):
                        weight *= 0.20
                weights.append(weight)
            kind = self.rng.choices(PIECES, weights=weights, k=1)[0]
        self.history.append(kind)
        if len(self.history) > 16:
            self.history.pop(0)
        return kind


def version_for_saved_run(summary: dict) -> str:
    """Old run summaries have no generator tag and used exact uniform draws."""
    if not isinstance(summary, dict):
        raise ValueError('Invalid saved run summary')
    provenance = summary.get('runtime')
    if not isinstance(provenance, dict):
        return LEGACY_RANDOMIZER
    version = provenance.get('piece_randomizer', LEGACY_RANDOMIZER)
    if version not in SUPPORTED_RANDOMIZERS:
        raise ValueError('Unsupported saved run piece randomizer')
    return version
