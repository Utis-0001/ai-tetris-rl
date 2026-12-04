"""A small, dependency-free, headless RL wrapper around the existing Game.

API (Gymnasium-style tuples; does not depend on gymnasium):
    observation, info = env.reset(seed=42)
    observation, reward, terminated, truncated, info = env.step("drop")

One action advances exactly ``frame_dt`` seconds of *simulated* game time,
including after hard drop / hold when a new piece has spawned.  No real-time
sleep, Pygame, network, or storage writes are performed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from game import Game

ACTIONS = ("noop", "left", "right", "cw", "ccw", "down", "drop", "hold")


@dataclass(frozen=True)
class RewardConfig:
    """Transparent Stage 2 baseline rewards; subject to Stage 3 experiments.

    The Tetris *game score* is kept separate from this RL reward.  The agent
    gets positive reward only for clearing lines, not for moving or dropping.
    """

    step_penalty: float = -0.01
    invalid_action_penalty: float = -0.05
    game_over_penalty: float = -10.0
    line_clear_rewards: tuple[float, float, float, float, float] = (
        0.0, 10.0, 30.0, 50.0, 80.0
    )

    def __post_init__(self) -> None:
        if len(self.line_clear_rewards) != 5:
            raise ValueError("line_clear_rewards must have 5 entries (0 through 4)")
        values = (
            self.step_penalty,
            self.invalid_action_penalty,
            self.game_over_penalty,
            *self.line_clear_rewards,
        )
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in values):
            raise ValueError("reward values must be finite numbers")


class TetrisEnv:
    """Single-player, deterministic-with-seed Tetris environment.

    The raw observation contains the 20x10 board, active piece, position,
    hold/next pieces and board features.  Discretization for tabular
    Q-Learning is intentionally postponed to Stage 3.

    ``terminated`` means game-over (top-out); ``truncated`` means the step
    budget was reached, with no game-over. Call reset() after either event.
    """

    actions = ACTIONS

    def __init__(
        self,
        seed: int | None = None,
        *,
        frame_dt: float = 0.1,
        max_steps: int = 3000,
        rewards: RewardConfig | None = None,
    ) -> None:
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer or None")
        if isinstance(frame_dt, bool) or not isinstance(frame_dt, (int, float)) or not math.isfinite(frame_dt) or not (0 < frame_dt <= 0.25):
            raise ValueError("frame_dt must be finite and in (0, 0.25]")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if rewards is not None and not isinstance(rewards, RewardConfig):
            raise TypeError("rewards must be a RewardConfig instance")

        self.seed = seed
        self.frame_dt = float(frame_dt)
        self.max_steps = max_steps
        self.rewards = rewards if rewards is not None else RewardConfig()
        self.game = Game(seed)
        self.steps = 0
        self._finished = self.game.game_over

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset the episode; no argument reuses the previous seed, if any."""
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("seed must be an integer or None")
            self.seed = seed
        self.game.reset(self.seed)
        self.steps = 0
        self._finished = self.game.game_over
        return self.game.observation(), {"seed": self.seed, "actions": self.actions}

    def observation(self) -> dict[str, Any]:
        """Return a copy, not a mutable reference to the game board."""
        return self.game.observation()

    def step(
        self, action: str
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if action not in self.actions:
            raise ValueError(f"Unknown action {action!r}; expected one of {self.actions}")
        if self._finished:
            raise RuntimeError("Episode finished; call reset() before step()")

        before_lines = self.game.lines
        before_score = self.game.score
        before_pieces = self.game.pieces

        result = self.game.act(action)
        # Game.act('drop') may return integer 0 on a successful drop that did
        # not clear a line.  Only the boolean singleton False means invalid.
        valid_action = result is not False
        if not self.game.game_over:
            self.game.update(self.frame_dt)
        self.steps += 1

        lines_cleared = self.game.lines - before_lines
        if not 0 <= lines_cleared <= 4:
            raise AssertionError("Unexpected number of lines cleared in a step")
        terminated = self.game.game_over
        truncated = self.steps >= self.max_steps and not terminated
        self._finished = terminated or truncated

        reward = self.rewards.step_penalty
        if not valid_action:
            reward += self.rewards.invalid_action_penalty
        reward += self.rewards.line_clear_rewards[lines_cleared]
        if terminated:
            reward += self.rewards.game_over_penalty

        info = {
            "action": action,
            "valid_action": valid_action,
            "lines_cleared": lines_cleared,
            "pieces_locked": self.game.pieces - before_pieces,
            "score_delta": self.game.score - before_score,
            "episode_steps": self.steps,
        }
        return self.game.observation(), float(reward), terminated, truncated, info
