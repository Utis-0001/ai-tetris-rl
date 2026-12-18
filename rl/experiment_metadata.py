"""Experiment provenance independent of Pygame and optional PyTorch imports."""
from __future__ import annotations

import platform
from dataclasses import asdict
from importlib import metadata

from .env import ACTIONS, RewardConfig, REWARD_VERSION
from piece_randomizer import DEFAULT_RANDOMIZER

EXPERIMENT_SCHEMA = 'ai-tetris-runtime-metadata-v1'


def _installed_version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def training_provenance(*, algorithm: str, encoder: str, gamma: float = 0.95) -> dict:
    """Record what was used, without requiring Git or exposing machine paths."""
    result = {
        'schema': EXPERIMENT_SCHEMA,
        'project_version': 'v0.4.0-stage5.9.5',
        'algorithm': algorithm,
        'encoder': encoder,
        'python_version': platform.python_version(),
        'torch_version': _installed_version('torch') if algorithm == 'dqn' else None,
        'numpy_version': _installed_version('numpy') if algorithm == 'dqn' else None,
        'action_space': list(ACTIONS),
        'piece_randomizer': DEFAULT_RANDOMIZER,
        'reward_version': REWARD_VERSION,
        'reward_config': asdict(RewardConfig()),
        'reward_gamma': gamma,
        'reward_terminal_rule': 'game_over_penalty on true top-out only; truncation=0',
        'reward_shaping_formula': 'gamma * potential_after - potential_before; terminal=0',
        'reward_efficiency_formula': 'cycle_penalty * recent_pose_revisit + idle_penalty * noop_without_progress',
        'cycle_history_poses': 5,
        'environment_tick_seconds': 0.1,
    }
    return result
