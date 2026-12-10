"""Read-only, bounded analytics for completed in-game Training Lab runs.

Works with existing Stage 4C-5.5 CSV / JSON artifacts; does not create files,
change model parameters, or add entries to teammate ZIP manifests.  pygame-free.
"""
from __future__ import annotations

import csv
import math
import uuid
from dataclasses import dataclass
from pathlib import Path

from .env import ACTIONS
from .q_learning import QLearningAgent
from .limits import MAX_TRAIN_EPISODES, MAX_TRAIN_CSV_BYTES, MAX_Q_MODEL_BYTES
from .diagnostics import q_value_statistics
from .training_lab_core import OUTPUT_ROOT

MAX_CSV_BYTES = MAX_TRAIN_CSV_BYTES
MAX_ROWS = MAX_TRAIN_EPISODES
MAX_POINTS = 320
METRICS = ('total_reward', 'score', 'lines', 'epsilon', 'steps',
           'unique_states', 'q_updates', 'mean_loss')
VALID_POLICIES = ('Q', 'DQN')


def _inside_run(folder: Path, root: Path) -> Path:
    folder = Path(folder)
    root = Path(root)
    if (folder.is_symlink() or not folder.is_dir()
            or folder.resolve().parent != root.resolve()
            or not folder.name.startswith('lab_')):
        raise ValueError('Analytics can only read a completed Training Lab model folder')
    return folder


def _readable_file(folder: Path, filename: str, root: Path, cap: int) -> Path:
    directory = _inside_run(folder, root)
    target = directory / filename
    if (target.is_symlink() or not target.is_file()
            or target.resolve().parent != directory.resolve()
            or target.stat().st_size > cap):
        raise ValueError(f'Missing, unsafe or oversized analytics file: {filename}')
    return target


def _positive_int(value: str, *, field: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid {field} in training record') from exc
    if number < 0:
        raise ValueError(f'Negative {field} in training record')
    return number


def _finite_float(value: str, *, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid {field} in training record') from exc
    if not math.isfinite(number):
        raise ValueError(f'Non-finite {field} in training record')
    return number


@dataclass(frozen=True)
class Curve:
    points: tuple[tuple[float, float], ...]
    episodes: int
    mean: float
    minimum: float
    maximum: float
    metric: str
    phase: str
    # A bucket is a mean over neighboring episodes, never an interpolated claim.
    bucket_size: int


def load_curve(folder: Path, variant: str, *, phase: str, metric: str,
               expected_episodes: int, root: Path = OUTPUT_ROOT) -> Curve:
    """Stream up to the configured episode cap in CSV rows; reduce to <=320 mean points for the GUI."""
    if variant not in VALID_POLICIES or phase not in ('train', 'eval') or metric not in METRICS:
        raise ValueError('Unsupported analytics selection')
    if type(expected_episodes) is not int or not 1 <= expected_episodes <= MAX_ROWS:
        raise ValueError('Invalid recorded episode count')
    filename = f'train_episodes_{variant}.csv' if phase == 'train' else 'evaluation_episodes.csv'
    path = _readable_file(folder, filename, root, MAX_CSV_BYTES)
    bucket_size = max(1, math.ceil(expected_episodes / MAX_POINTS))
    points: list[tuple[float, float]] = []
    group: list[float] = []
    first_x = 0.0
    count = 0
    total = 0.0
    minimum = float('inf')
    maximum = float('-inf')
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {'episode', metric}.issubset(reader.fieldnames):
            raise ValueError('Training CSV is missing chart columns')
        if phase == 'eval' and 'variant' not in reader.fieldnames:
            raise ValueError('Evaluation CSV is missing variant column')
        for row_index, row in enumerate(reader):
            if row_index >= MAX_ROWS:
                raise ValueError('Too many analytics rows in CSV')
            if phase == 'eval' and row.get('variant') != variant:
                continue
            ep = _positive_int(row.get('episode'), field='episode')
            if ep < 1:
                raise ValueError('Episode index must be positive')
            val = _finite_float(row.get(metric), field=metric)
            count += 1
            if count > expected_episodes:
                raise ValueError('Training CSV exceeds configured episode count')
            if not group:
                first_x = float(ep)
            group.append(val)
            total += val
            minimum = min(minimum, val)
            maximum = max(maximum, val)
            if len(group) == bucket_size:
                points.append((first_x, sum(group) / len(group)))
                group.clear()
    if group:
        points.append((first_x, sum(group) / len(group)))
    return Curve(tuple(points), count, total / count if count else 0.0,
                 minimum if count else 0.0, maximum if count else 0.0,
                 metric, phase, bucket_size)


def load_actions(folder: Path, variant: str, *, root: Path = OUTPUT_ROOT) -> list[dict]:
    if variant not in VALID_POLICIES:
        raise ValueError('Unsupported policy')
    path = _readable_file(folder, 'action_counts.csv', root, MAX_CSV_BYTES)
    counts = {}
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {'variant', 'action', 'count', 'invalid_count'}.issubset(reader.fieldnames):
            raise ValueError('Action CSV is missing expected columns')
        for n, item in enumerate(reader):
            if n > 64:
                raise ValueError('Too many action count rows')
            if item.get('variant') != variant:
                continue
            action = item.get('action')
            if action not in ACTIONS or action in counts:
                raise ValueError('Invalid or duplicate action count row')
            count = _positive_int(item.get('count'), field='action count')
            invalid = _positive_int(item.get('invalid_count'), field='invalid actions')
            if invalid > count:
                raise ValueError('Invalid action count exceeds total actions')
            counts[action] = (count, invalid)
    if set(counts) != set(ACTIONS):
        raise ValueError('Action CSV lacks counts for some actions')
    total = sum(row[0] for row in counts.values())
    return [{'action': action, 'count': counts[action][0],
             'percentage': 100.0 * counts[action][0] / total if total else 0.0,
             'invalid_count': counts[action][1]}
            for action in ACTIONS]


@dataclass
class QTableReport:
    encoder: str
    states: int
    updates: int
    statistics: dict
    # Ordered list of (state, values), containing only the saved model entries.
    rows: list[tuple[tuple[int, ...], tuple[float, ...]]]


def load_qtable(folder: Path, variant: str, *, root: Path = OUTPUT_ROOT) -> QTableReport:
    if variant != 'Q':
        raise ValueError('DQN has no Q-Table; it uses neural network weights')
    filename = f'model_{variant}.json'
    path = _readable_file(folder, filename, root, MAX_Q_MODEL_BYTES)
    agent, config = QLearningAgent.load(path)
    # Preserve the file's original state order; never mutate the trained model.
    rows = [(state, tuple(values)) for state, values in sorted(agent.q_table.items())]
    return QTableReport(agent.encoder_version, len(rows), agent.updates,
                        q_value_statistics(agent), rows)


def export_qtable_csv(folder: Path, variant: str, *, destination: Path,
                      root: Path = OUTPUT_ROOT) -> Path:
    """Explicit user export; creates a NEW CSV outside the model's result folder.

    Never modifies a model, changes its ZIP manifest or overwrites a prior export.
    """
    report = load_qtable(folder, variant, root=root)
    destination = Path(destination)
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError('Unsafe Q-Table export folder')
    destination.mkdir(parents=True, exist_ok=True)
    # Random, run-scoped file name rather than user-supplied display text.
    filename = f'{Path(folder).name}_{variant}_qtable_{uuid.uuid4().hex[:8]}.csv'
    target = destination / filename
    from .state_encoder import fields_for_encoder
    with target.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([*fields_for_encoder(report.encoder), *(f'q_{action}' for action in ACTIONS), 'best_actions'])
        for state, values in report.rows:
            highest = max(values)
            best = ','.join(action for action, value in zip(ACTIONS, values)
                            if value == highest)
            writer.writerow([*state, *values, best])
    return target
