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


def training_provenance(*, algorithm: str, encoder: str) -> dict:
    """Record what was used, without requiring Git or exposing machine paths."""
    result = {
        'schema': EXPERIMENT_SCHEMA,
        'project_version': 'v0.4.0-stage5.7',
        'algorithm': algorithm,
        'encoder': encoder,
        'python_version': platform.python_version(),
        'torch_version': _installed_version('torch') if algorithm == 'dqn' else None,
        'numpy_version': _installed_version('numpy') if algorithm == 'dqn' else None,
        'action_space': list(ACTIONS),
        'piece_randomizer': DEFAULT_RANDOMIZER,
        'reward_version': REWARD_VERSION,
        'reward_config': asdict(RewardConfig()),
        'reward_new_holes_column': 'R1 combined bounded placement adjustment; legacy field name',
        'environment_tick_seconds': 0.1,
    }
    return result
