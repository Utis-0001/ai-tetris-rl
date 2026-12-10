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
from piece_randomizer import DEFAULT_RANDOMIZER, SUPPORTED_RANDOMIZERS

REWARD_VERSION = "potential-line-clear-efficiency-terminal-v6"

ACTIONS = ("noop", "left", "right", "cw", "ccw", "down", "drop", "hold")


@dataclass(frozen=True)
class RewardConfig:
    """R4: R3 plus a true-terminal top-out cost."""

    step_penalty: float = -0.002
    invalid_action_penalty: float = -0.05
    game_over_penalty: float = -6.0
    cycle_penalty: float = -0.02
    idle_penalty: float = -0.004
    line_clear_rewards: tuple[float, float, float, float, float] = (
        0.0, 10.0, 30.0, 50.0, 80.0
    )
    potential_base: float = 3.8
    holes_weight: float = 1.5
    depth_weight: float = 0.7
    aggregate_weight: float = 0.7
    height_weight: float = 0.6
    bumpiness_weight: float = 0.3
    near_line_weight: float = 0.6

    def __post_init__(self) -> None:
        if len(self.line_clear_rewards) != 5:
            raise ValueError("line_clear_rewards must have 5 entries (0 through 4)")
        values = (*self.line_clear_rewards, self.step_penalty,
                  self.invalid_action_penalty, self.game_over_penalty,
                  self.cycle_penalty, self.idle_penalty, self.potential_base, self.holes_weight, self.depth_weight,
                  self.aggregate_weight, self.height_weight, self.bumpiness_weight,
                  self.near_line_weight)
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise ValueError("reward values must be finite numbers")
        if not -0.05 <= self.cycle_penalty <= 0 or not -0.05 <= self.idle_penalty <= 0:
            raise ValueError('Efficiency penalties must be in [-0.05, 0]')
        costs = (self.holes_weight, self.depth_weight, self.aggregate_weight,
                 self.height_weight, self.bumpiness_weight)
        if min(*costs, self.near_line_weight) < 0 or self.potential_base + 1e-12 < sum(costs):
            raise ValueError("potential must remain nonnegative")

    def potential(self, board, features=None) -> float:
        """Locked-board quality, independent of active-piece rotation/position.

        Hole depth counts occupied cells above each hole. A near row must have
        8 or 9 filled cells and each gap must have an unobstructed vertical path.
        This is a proxy, not a proof that a tetromino can complete the row.
        """
        f = board.features() if features is None else features
        grid = board.grid
        rows, cols = len(grid), len(grid[0])
        above = [0] * cols
        depth = 0
        near = 0.0
        for row in grid:
            gaps = [x for x, cell in enumerate(row) if cell is None]
            if 1 <= len(gaps) <= 2 and all(above[x] == 0 for x in gaps):
                near += 1.0 if len(gaps) == 1 else 0.5
            for x, cell in enumerate(row):
                if cell is None:
                    depth += above[x]
                else:
                    above[x] += 1
        return (self.potential_base
                - self.holes_weight * f['holes'] / (f['holes'] + 12)
                - self.depth_weight * depth / (depth + 30)
                - self.aggregate_weight * f['aggregate_height'] / (f['aggregate_height'] + 45)
                - self.height_weight * f['max_height'] / rows
                - self.bumpiness_weight * f['bumpiness'] / (f['bumpiness'] + 15)
                + self.near_line_weight * near / (near + 1))


def reward_for_saved_run(summary: dict[str, Any]) -> RewardConfig:
    """Read versioned rewards for a completed Training Lab run (no mutation).

    Models without the current reward version are rejected.
    """
    if not isinstance(summary, dict):
        raise ValueError('Invalid saved run summary')
    runtime = summary.get('runtime') or {}
    if not isinstance(runtime, dict):
        raise ValueError('Invalid reward runtime metadata')
    version = runtime.get('reward_version')
    if version == REWARD_VERSION:
        return RewardConfig()
    raise ValueError(f'Incompatible reward version: {version!r}; R4 required')


class TetrisEnv:
    """Single-player, deterministic-with-seed Tetris environment.

    The raw observation contains the 20x10 board, active piece, position,
    hold/next pieces and board features. Tabular Q-Learning encodes this
    observation with the current 13-field state encoder.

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
        piece_randomizer: str = DEFAULT_RANDOMIZER,
        gamma: float = 0.95,
    ) -> None:
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer or None")
        if isinstance(frame_dt, bool) or not isinstance(frame_dt, (int, float)) or not math.isfinite(frame_dt) or not (0 < frame_dt <= 0.25):
            raise ValueError("frame_dt must be finite and in (0, 0.25]")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if rewards is not None and not isinstance(rewards, RewardConfig):
            raise TypeError("rewards must be a RewardConfig instance")

        if piece_randomizer not in SUPPORTED_RANDOMIZERS:
            raise ValueError("Unsupported piece_randomizer version")
        if type(gamma) not in (float, int) or not math.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0,1]")
        self.gamma = float(gamma)
        self.seed = seed
        self.piece_randomizer = piece_randomizer
        self.frame_dt = float(frame_dt)
        self.max_steps = max_steps
        self.rewards = rewards if rewards is not None else RewardConfig()
        self.game = Game(seed, piece_randomizer=piece_randomizer)
        self.steps = 0
        self.discounted_task_reward = self.discounted_reward = self.shaping_total = 0.0
        self.efficiency_total = self.discounted_efficiency = 0.0
        self.terminal_total = self.discounted_terminal = 0.0
        self.cycle_count = self.idle_count = 0
        self._finished = self.game.game_over

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset the episode; no argument reuses the previous seed, if any."""
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("seed must be an integer or None")
            self.seed = seed
        self.game.reset(self.seed)
        self.steps = 0
        self.discounted_task_reward = self.discounted_reward = self.shaping_total = 0.0
        self.efficiency_total = self.discounted_efficiency = 0.0
        self.terminal_total = self.discounted_terminal = 0.0
        self.cycle_count = self.idle_count = 0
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
        before_features = self.game.board.features()
        before_holes = before_features["holes"]
        phi_before = self.rewards.potential(self.game.board, before_features)

        before_y = self.game.y
        result = self.game.act(action)
        cycle = self.game.last_cycle
        # Game.act('drop') may return integer 0 on a successful drop that did
        # not clear a line.  Only the boolean singleton False means invalid.
        valid_action = result is not False
        if not self.game.game_over:
            self.game.update(self.frame_dt)
        self.steps += 1

        lines_cleared = self.game.lines - before_lines
        pieces_locked = self.game.pieces - before_pieces
        after_features = self.game.board.features()
        holes_after = after_features["holes"]
        hole_delta = holes_after-before_holes
        height_delta = after_features["max_height"]-before_features["max_height"]
        bump_delta = after_features["bumpiness"]-before_features["bumpiness"]
        new_holes = max(0, holes_after - before_holes)
        if not 0 <= lines_cleared <= 4:
            raise AssertionError("Unexpected number of lines cleared in a step")
        terminated = self.game.game_over
        truncated = self.steps >= self.max_steps and not terminated
        self._finished = terminated or truncated

        reward = self.rewards.step_penalty
        if not valid_action:
            reward += self.rewards.invalid_action_penalty
        reward += self.rewards.line_clear_rewards[lines_cleared]
        # True termination has zero potential; truncation retains bootstrap.
        phi_after = 0.0 if terminated else (self.rewards.potential(self.game.board, after_features)
                                             if pieces_locked else phi_before)
        shaping = self.gamma * phi_after - phi_before
        reward += shaping
        idle = action == 'noop' and not pieces_locked and self.game.y == before_y and not terminated
        efficiency = self.rewards.cycle_penalty * cycle + self.rewards.idle_penalty * idle
        reward += efficiency
        self.cycle_count += cycle
        self.idle_count += idle
        self.efficiency_total += efficiency
        terminal = self.rewards.game_over_penalty if terminated else 0.0
        reward += terminal
        self.terminal_total += terminal

        discount = self.gamma ** (self.steps - 1)
        self.discounted_task_reward += discount * (reward - shaping)
        self.discounted_reward += discount * reward
        self.discounted_efficiency += discount * efficiency
        self.discounted_terminal += discount * terminal
        self.shaping_total += shaping

        info = {
            "action": action,
            "valid_action": valid_action,
            "lines_cleared": lines_cleared,
            "pieces_locked": pieces_locked,
            "holes_before": before_holes,
            "holes_after": holes_after,
            "new_holes": new_holes,
            "hole_delta": hole_delta, "max_height_delta": height_delta,
            "bumpiness_delta": bump_delta,
            "potential_before": phi_before, "potential_after": phi_after,
            "reward_shaping": shaping, "reward_gamma": self.gamma,
            "reward_terminal": terminal, "reward_efficiency": efficiency, "cycle_revisit": cycle, "idle_no_progress": idle,
            "score_delta": self.game.score - before_score,
            "episode_steps": self.steps,
        }
        return self.game.observation(), float(reward), terminated, truncated, info
