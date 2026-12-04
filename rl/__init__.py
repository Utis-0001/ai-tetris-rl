"""Headless Tetris reinforcement-learning environment and baseline agents.

No pygame, neural-network, or external RL framework dependency.
"""

from .env import ACTIONS, RewardConfig, TetrisEnv

__all__ = ["ACTIONS", "RewardConfig", "TetrisEnv"]
