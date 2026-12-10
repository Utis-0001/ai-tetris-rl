"""Stage 4A read-only diagnostics for an already trained Stage 3 Q-learning model.

No model updates, no pygame, no file output unless --out is explicitly supplied.
Example:
  python -m rl.run_diagnostics --model training_outputs/stage3_ql_A1/model.json \
      --episodes 30 --seed 300000 --out training_outputs/stage4a_diagnosis_A1
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from .diagnostics import (DIAGNOSTIC_VERSION, EpisodeTracker,
                          diagnostic_metrics, q_state_probe, q_value_statistics)
from .env import ACTIONS, TetrisEnv
from .limits import MAX_TRAIN_CSV_BYTES, MAX_TRAIN_EPISODES
from .q_learning import QLearningAgent
from .random_agent import RandomAgent
from .run_q_learning import TrainingOptions, _disjoint_seed_ranges, _output_directory
from .state_encoder import ENCODER_VERSION, encode_state

DIAG_FIELDS = (
    'policy', 'episode', 'environment_seed', 'score', 'lines', 'pieces',
    'steps', 'steps_per_piece', 'total_reward', 'reward_step', 'reward_invalid',
    'reward_lines', 'reward_shaping', 'reward_efficiency', 'discounted_efficiency', 'cycle_revisits', 'idle_no_progress_steps', 'discounted_reward', 'discounted_task_reward', 'discounted_shaping', 'reward_terminal', 'discounted_terminal',
    'invalid_actions', 'invalid_rate',
    'line_clear_events', 'line_clear_total', 'mean_holes', 'max_holes', 'final_holes',
    'mean_aggregate_height', 'max_aggregate_height', 'final_aggregate_height',
    'unseen_state_steps', 'unseen_state_rate', 'greedy_tied_steps',
    'greedy_tied_rate', 'terminated', 'truncated',
)
CURVE_FIELDS = ('episode_start', 'episode_end', 'episodes', 'mean_score',
                'mean_lines', 'mean_reward', 'mean_steps', 'episodes_with_lines')
ACTION_FIELDS = ('policy', 'action', 'count', 'percentage', 'invalid_count')
MAX_CSV_BYTES = MAX_TRAIN_CSV_BYTES
MAX_CSV_ROWS = MAX_TRAIN_EPISODES
MAX_CURVE_BINS = 2_000


def _input_in_training_outputs(path: str | Path, *, label: str) -> Path:
    project = Path(__file__).resolve().parents[1]
    root = (project / 'training_outputs').resolve()
    candidate = Path(path)
    resolved = (candidate if candidate.is_absolute() else project / candidate).resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError(f'{label} must be inside training_outputs/')
    if not resolved.is_file():
        raise FileNotFoundError(f'{label} file not found: {resolved}')
    return resolved


def read_training_curve(csv_path: Path, *, window: int = 25) -> list[dict[str, Any]]:
    """Aggregate Stage 3 training CSV without modifying it.

    Requires full Stage 3 per-episode sequence; rejects malformed/huge CSV.
    """
    if type(window) is not int or window < 1 or window > 100_000:
        raise ValueError('window must be an integer in 1..100000')
    if csv_path.stat().st_size > MAX_CSV_BYTES:
        raise ValueError('training CSV exceeds size limit')
    bins: list[dict[str, Any]] = []
    batch: list[dict[str, Any]] = []
    count = 0
    with csv_path.open('r', encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {'episode', 'score', 'lines', 'total_reward', 'steps'}.issubset(reader.fieldnames):
            raise ValueError('Invalid Stage 3 training CSV columns')
        for row in reader:
            count += 1
            if count > MAX_CSV_ROWS:
                raise ValueError('training CSV has too many rows')
            try:
                ep = int(row['episode'])
                score, lines, reward, steps = (float(row[k]) for k in ('score', 'lines', 'total_reward', 'steps'))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f'Invalid training CSV row {count}') from exc
            if ep != count or not all(math.isfinite(v) for v in (score, lines, reward, steps)) or lines < 0 or steps < 1:
                raise ValueError(f'Invalid training CSV row {count}')
            batch.append({'episode': ep, 'score': score, 'lines': lines, 'total_reward': reward, 'steps': steps})
            if len(batch) >= window:
                bins.append(_curve_bin(batch))
                if len(bins) > MAX_CURVE_BINS:
                    raise ValueError('Too many curve bins; increase --window')
                batch = []
        if batch:
            bins.append(_curve_bin(batch))
            if len(bins) > MAX_CURVE_BINS:
                raise ValueError('Too many curve bins; increase --window')
    if not bins:
        raise ValueError('Training CSV is empty')
    return bins


def _curve_bin(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'episode_start': batch[0]['episode'], 'episode_end': batch[-1]['episode'],
        'episodes': len(batch),
        'mean_score': round(statistics.fmean(x['score'] for x in batch), 4),
        'mean_lines': round(statistics.fmean(x['lines'] for x in batch), 4),
        'mean_reward': round(statistics.fmean(x['total_reward'] for x in batch), 4),
        'mean_steps': round(statistics.fmean(x['steps'] for x in batch), 4),
        'episodes_with_lines': sum(x['lines'] > 0 for x in batch),
    }


def render_learning_curve(curve: list[dict[str, Any]]) -> str:
    """Dependency-free SVG with three small diagnostic traces (not fitted curves)."""
    if not curve:
        raise ValueError('curve data required')
    width, height = 920, 710
    metrics = [('mean_score', 'Mean game score', '#386cb0'),
               ('mean_lines', 'Mean cleared lines', '#258b66'),
               ('mean_reward', 'Mean training reward', '#ba5b43')]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Binned Stage 3 training curves">',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             '<text x="54" y="38" font-size="23" font-family="sans-serif" font-weight="bold">Stage 3 training curves (binned)</text>',
             '<text x="54" y="60" font-size="13" font-family="sans-serif" fill="#555">Score, cleared lines and reward; descriptive only, not evidence of convergence</text>']
    x1, x2 = 65, 877
    count = len(curve)
    for panel, (field, title, color) in enumerate(metrics):
        y_top, y_bottom = 104 + panel * 203, 249 + panel * 203
        values = [float(row[field]) for row in curve]
        lo, hi = min(values), max(values)
        if math.isclose(lo, hi):
            padding = max(1., abs(lo) * .05)
            lo -= padding
            hi += padding
        else:
            padding = (hi - lo) * .1
            lo -= padding
            hi += padding
        def xy(i: int, val: float) -> tuple[float, float]:
            x = x1 + (x2 - x1) * (i / (count - 1) if count > 1 else .5)
            y = y_bottom - (val - lo) / (hi - lo) * (y_bottom - y_top)
            return x, y
        pts = ' '.join(f'{x:.1f},{y:.1f}' for i, v in enumerate(values) for x, y in [xy(i, v)])
        parts.extend([
            f'<text x="65" y="{y_top-14}" font-size="16" font-family="sans-serif" font-weight="600">{html.escape(title)}</text>',
            f'<line x1="{x1}" y1="{y_bottom}" x2="{x2}" y2="{y_bottom}" stroke="#b0b0b0"/>',
            f'<line x1="{x1}" y1="{y_top}" x2="{x1}" y2="{y_bottom}" stroke="#b0b0b0"/>',
            f'<text x="6" y="{y_top+7}" font-size="12" font-family="monospace" fill="#555">{hi:.2f}</text>',
            f'<text x="6" y="{y_bottom}" font-size="12" font-family="monospace" fill="#555">{lo:.2f}</text>',
            f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{pts}"/>',
            f'<text x="{x1}" y="{y_bottom+18}" font-size="12" font-family="sans-serif">episode {curve[0]["episode_start"]}</text>',
            f'<text x="{x2}" y="{y_bottom+18}" text-anchor="end" font-size="12" font-family="sans-serif">episode {curve[-1]["episode_end"]}</text>',
        ])
        for i, v in enumerate(values):
            x, y = xy(i, v)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="{color}"/>')
    parts.append('</svg>')
    return '\n'.join(parts) + '\n'


def run_diagnostics(agent: QLearningAgent, options: TrainingOptions, *,
                    episodes: int = 30, seed: int = 300_000) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if type(episodes) is not int or not 1 <= episodes <= 100_000:
        raise ValueError('episodes must be an integer in 1..100000')
    if type(seed) is not int:
        raise ValueError('seed must be integer')
    if not _disjoint_seed_ranges(options.seed, options.episodes, seed, episodes):
        raise ValueError('Diagnostic seeds overlap training seeds')
    # Explicitly keep this evaluation separate from the Stage 3 training-time evaluation.
    if not _disjoint_seed_ranges(options.eval_seed, options.eval_episodes, seed, episodes):
        raise ValueError('Diagnostic seeds overlap the Stage 3 evaluation seeds')

    env = TetrisEnv(max_steps=options.max_steps, frame_dt=options.frame_dt, gamma=agent.gamma)
    rows: list[dict[str, Any]] = []
    counts: dict[str, Counter] = {'q_learning': Counter(), 'random_weighted': Counter()}
    invalid_counts: dict[str, Counter] = {'q_learning': Counter(), 'random_weighted': Counter()}
    old_table = {k: v[:] for k, v in agent.q_table.items()}
    old_updates = agent.updates
    old_rng_state = agent.rng.getstate()
    for policy in ('q_learning', 'random_weighted'):
        for index in range(episodes):
            env_seed = seed + index
            obs, _ = env.reset(seed=env_seed)
            random_policy = RandomAgent(seed + 1_000_000 + index) if policy == 'random_weighted' else None
            # Match Stage 3 evaluation RNG seeding exactly.
            action_rng = random.Random(seed + 20_000_000 + index)
            tracker = EpisodeTracker(policy=policy, rewards=env.rewards)
            while True:
                known, tied = q_state_probe(agent, obs) if policy == 'q_learning' else (None, None)
                action = (agent.choose_action(encode_state(obs, version=agent.encoder_version),
                                              epsilon=0., rng=action_rng,
                                              allowed_actions=env.game.legal_actions())
                          if policy == 'q_learning' else random_policy.choose_action(obs))
                obs, reward, terminated, truncated, info = env.step(action)
                tracker.observe(action, reward=reward, info=info, obs_after=obs,
                                terminated=terminated, state_known=known, greedy_tied=tied)
                if terminated or truncated:
                    rows.append(tracker.row(index + 1, env_seed, env.game.score,
                                            env.game.lines, env.game.pieces, terminated, truncated))
                    counts[policy].update(tracker.action_counts)
                    invalid_counts[policy].update(tracker.invalid_counts)
                    break
    if agent.q_table != old_table or agent.updates != old_updates or agent.rng.getstate() != old_rng_state:
        raise AssertionError('Diagnostic run changed Q-model or training RNG')
    action_rows = []
    for policy in ('q_learning', 'random_weighted'):
        total = sum(counts[policy].values())
        for action in ACTIONS:
            action_rows.append({'policy': policy, 'action': action,
                                'count': counts[policy][action],
                                'percentage': round(100 * counts[policy][action] / total, 4) if total else 0.,
                                'invalid_count': invalid_counts[policy][action]})
    q_rows = [r for r in rows if r['policy'] == 'q_learning']
    rand_rows = [r for r in rows if r['policy'] == 'random_weighted']
    summary = {
        'diagnostics_version': DIAGNOSTIC_VERSION,
        'environment': 'tetris-v0.4.0-stage3',
        'encoder': agent.encoder_version,
        'mode': 'no_training_read_only_diagnostics',
        'evaluation_seed': seed, 'evaluation_episodes_per_policy': episodes,
        'frame_dt': options.frame_dt, 'max_steps': options.max_steps,
        'q_table_states': len(agent.q_table), 'q_updates_before_after': [old_updates, agent.updates],
        'q_values': q_value_statistics(agent),
        'q_learning': diagnostic_metrics(q_rows),
        'random_weighted': diagnostic_metrics(rand_rows),
        'reward_decomposition_note': 'Per-step reward reconstructed from unchanged RewardConfig; total reward equals sum of components.',
        'limitations': [
            'Same initial Tetris seeds; agent actions differ, so sequences and piece counts can diverge.',
            'Random baseline is weighted towards hard drop, while Q-learning uses greedy Q values with seeded tie breaks.',
            'High action count is a symptom only; it does not prove deliberate stalling.',
            'Q-learning State Encoder is lossy and unseen states use zero-Q random tie breaks.',
            'Results describe one trained model and one held-out seed range; not a multi-seed significance test.',
        ],
    }
    return rows, action_rows, summary


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open('x', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_diagnostics(out: str | Path, *, rows: list[dict[str, Any]],
                       actions: list[dict[str, Any]], summary: dict[str, Any],
                       curve: list[dict[str, Any]]) -> Path:
    """Only create a NEW folder inside training_outputs/. Never overwrite."""
    dest = _output_directory(out)
    dest.mkdir(parents=True, exist_ok=False)
    _write_csv(dest / 'diagnostic_episodes.csv', DIAG_FIELDS, rows)
    _write_csv(dest / 'action_counts.csv', ACTION_FIELDS, actions)
    _write_csv(dest / 'learning_curve.csv', CURVE_FIELDS, curve)
    with (dest / 'learning_curve.svg').open('x', encoding='utf-8') as stream:
        stream.write(render_learning_curve(curve))
    with (dest / 'diagnostics_summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description='Stage 4A: read-only diagnostics for an existing Stage 3 model')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--seed', type=int, default=300_000)
    parser.add_argument('--train-csv', type=Path, default=None,
                        help='Optional Stage 3 train_episodes.csv; defaults to model folder/train_episodes.csv')
    parser.add_argument('--window', type=int, default=25, help='Episodes per training curve bin')
    parser.add_argument('--out', type=Path, default=None,
                        help='Optional NEW directory under project training_outputs/')
    args = parser.parse_args()
    try:
        # Preflight all user supplied file paths and output conflicts before running.
        model_path = _input_in_training_outputs(args.model, label='--model')
        train_csv = _input_in_training_outputs(
            args.train_csv if args.train_csv is not None else model_path.parent / 'train_episodes.csv',
            label='--train-csv')
        if args.out is not None:
            output_path = _output_directory(args.out)
            if output_path.exists():
                raise FileExistsError(f'Output directory already exists: {output_path}')
        agent, settings = QLearningAgent.load(model_path)
        options = TrainingOptions(**settings)
        curve = read_training_curve(train_csv, window=args.window)
        if curve[-1]['episode_end'] != options.episodes:
            raise ValueError('Training CSV episode count differs from the saved model config')
        rows, actions, summary = run_diagnostics(agent, options, episodes=args.episodes, seed=args.seed)
        summary['training_curve'] = {
            'window': args.window, 'number_of_bins': len(curve),
            'recorded_training_episodes': curve[-1]['episode_end'],
        }
        summary['model_filename'] = model_path.name
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if args.out is not None:
            dest = export_diagnostics(args.out, rows=rows, actions=actions,
                                      summary=summary, curve=curve)
            print(f'Results: {dest}')
    except (ValueError, TypeError, FileNotFoundError, FileExistsError, OSError, MemoryError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
