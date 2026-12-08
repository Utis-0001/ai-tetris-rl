"""Seeded action baseline. This is not a trained RL agent."""

from __future__ import annotations

import random

from .env import ACTIONS

# Slight preference for hard drop keeps the baseline fast and bounded while
# exercising every action, including hold and no-op.
DEFAULT_WEIGHTS = (1, 2, 2, 2, 2, 2, 5, 1)


class RandomAgent:
    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def choose_action(self, observation: dict | None = None) -> str:
        """The baseline intentionally ignores the observation."""
        return self._rng.choices(ACTIONS, weights=DEFAULT_WEIGHTS, k=1)[0]
