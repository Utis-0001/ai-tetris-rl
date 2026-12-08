"""Controlled Stage 4B action-selection ablations.

B0: Stage 3 behavior, untouched (uniform random tie breaks).
B1: same Q values and epsilon exploration, but exclude noop from greedy ties
    if there is at least one other maximal-Q action.
B2: Stage 3 tie behavior, but only consider actions predicted to be valid by
    read-only checks against the current Game. Next-state Q bootstrap is also
    restricted to valid actions during retraining.

These interventions do not change the game, reward, or state encoder. Exact
validity checks mirror Game.move/rotate/down/hold_piece. B2 is NOT B1+B2.
"""
from __future__ import annotations

import math
import random

from game import Game

from .env import ACTIONS
from .q_learning import QLearningAgent

POLICIES = ('B0', 'B1', 'B2')
_ROTATION_KICKS = ((0, 0), (-1, 0), (1, 0), (-2, 0), (2, 0),
                   (0, -1), (-1, -1), (1, -1), (0, -2))


def legal_actions(game: Game) -> tuple[str, ...]:
    """Non-mutating validity mask; returns actions in Stage 2 action order."""
    if not isinstance(game, Game):
        raise TypeError('game must be a Game instance')
    if game.game_over:
        return ()

    def rotatable(delta: int) -> bool:
        if game.kind == 'O':
            return False
        target = (game.rotation + delta) % 4
        return any(game.board.fits(game.cells(game.x + dx, game.y + dy, target))
                   for dx, dy in _ROTATION_KICKS)

    possible = {
        'noop': True,
        'left': game.board.fits(game.cells(x=game.x - 1)),
        'right': game.board.fits(game.cells(x=game.x + 1)),
        'cw': rotatable(1),
        'ccw': rotatable(-1),
        'down': not game.grounded(),
        'drop': True,
        'hold': not game.hold_used,
    }
    return tuple(action for action in ACTIONS if possible[action])


def choose_policy_action(agent: QLearningAgent, state: tuple[int, ...], *,
                         policy: str, epsilon: float = 0.0,
                         rng: random.Random | None = None,
                         game: Game | None = None) -> str:
    """Select an action without mutating the Q-table or game.

    B0 delegates to the original implementation to preserve exact Stage 3
    behavior and RNG stream. B1 only changes greedy tie breaks. B2 changes
    allowed actions for both exploration and greedy selection.
    """
    if policy not in POLICIES:
        raise ValueError('unknown policy variant')
    if type(epsilon) not in (float, int) or not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError('epsilon must be a finite number in [0,1]')
    if policy == 'B0':
        return agent.choose_action(state, epsilon=epsilon, rng=rng)
    if policy == 'B2':
        if game is None:
            raise ValueError('B2 requires current Game for legal action mask')
        eligible = legal_actions(game)
        if not eligible:
            raise ValueError('No legal actions: game already over')
    else:
        eligible = ACTIONS
    values = agent._values(state)  # validation + non-materializing lookup
    source = agent.rng if rng is None else rng
    if source.random() < epsilon:
        return source.choice(eligible)
    maximum = max(values[ACTIONS.index(a)] for a in eligible)
    tied = [a for a in eligible if values[ACTIONS.index(a)] == maximum]
    if policy == 'B1' and 'noop' in tied and len(tied) > 1:
        tied.remove('noop')
    return source.choice(tied)
