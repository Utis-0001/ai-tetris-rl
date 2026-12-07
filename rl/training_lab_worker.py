"""Child process used by the in-game AI Training Lab (NO pygame imports).

Progress and occasional real training-board frames are delivered to the parent
via one-way stdout JSON lines. Artifacts are built in a uniquely named staging
folder and published only after successful completion. No old results touched.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

from .training_lab_core import LabSettings, OUTPUT_ROOT, LAB_EVENT_PREFIX
from .run_policy_ablation import (train_variant, evaluate_variant,
                                  MODEL_CONFIG_KEY, EPISODE_FIELDS, ACTION_FIELDS,
                                  STAGE4B_VERSION)
from .run_q_learning import TRAIN_FIELDS
from .state_encoder import ENCODER_VERSION


def emit(event: str, **data) -> None:
    print(LAB_EVENT_PREFIX + json.dumps({'type': event, **data}, separators=(',', ':'),
                                        ensure_ascii=True, allow_nan=False), flush=True)


class FrameStream:
    """Pygame-free observer.  Show is called AFTER the real env.step()."""
    def __init__(self, speed: float, *, frame_dt: float = 0.1):
        self.delay = frame_dt / speed

    def show(self, game, *, policy: str, phase: str, episode: int,
             action: str, epsilon: float = 0) -> bool:
        # Copy the grid, active and ghost pieces; the parent never changes env.
        obs = game.observation()
        emit('frame', policy=policy, phase=phase, episode=episode,
             action=action, epsilon=round(epsilon, 6), board=obs['board'],
             kind=obs['piece'], active=list(game.cells()) if not game.game_over else [],
             ghost=list(game.cells(y=game.ghost_y())) if not game.game_over else [],
             hold=game.hold, next=obs['next'],
             score=game.score, lines=game.lines, pieces=game.pieces,
             game_over=game.game_over)
        if self.delay:
            time.sleep(self.delay)
        return True


def write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict]):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_artifacts(settings: LabSettings, run_id: str,
                    agents: dict, rows: dict, train_results: dict,
                    eval_rows: list, action_rows: list, results: dict) -> Path:
    """New staged run; no preexisting file is overwritten/deleted."""
    stage = OUTPUT_ROOT / f'.pending_{run_id}'
    final = OUTPUT_ROOT / run_id
    if stage.exists() or final.exists():
        raise FileExistsError(f'Existing training run: {run_id}')
    stage.mkdir(parents=True, exist_ok=False)
    if settings.algorithm == 'dqn':
        from .dqn_lab import run_dqn
        return run_dqn(settings, run_id, root=OUTPUT_ROOT, emit=emit,
                       frame_stream_class=FrameStream)
    options = settings.training_options()
    variants = tuple(agents)
    summary = dict(experiment=STAGE4B_VERSION, interface='in_game_training_lab_v1',
                   algorithm='tabular_q_learning', encoder=ENCODER_VERSION,
                   mode='train', variants=list(variants),
                   training_config=asdict(options), lab_config=asdict(settings),
                   train_results=train_results, results=results,
                   interpretation='separately_trained_policies_same_seeds_and_reward')
    for variant in variants:
        agents[variant].save(stage / f'model_{variant}.json',
                             training_config={**asdict(options), MODEL_CONFIG_KEY: variant,
                                              'algorithm': settings.algorithm,
                                              'model_name': settings.model_name})
        write_csv(stage / f'train_episodes_{variant}.csv', TRAIN_FIELDS, rows[variant])
    write_csv(stage / 'evaluation_episodes.csv', EPISODE_FIELDS, eval_rows)
    write_csv(stage / 'action_counts.csv', ACTION_FIELDS, action_rows)
    (stage / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                 allow_nan=False) + '\n', encoding='utf-8')
    hashes = {}
    for path in sorted(stage.iterdir()):
        if path.is_file():
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (stage / 'manifest.json').write_text(
        json.dumps({'schema': 'ai-tetris-lab-results-v1', 'sha256': hashes}, indent=2) + '\n',
        encoding='utf-8')
    # A self-contained ZIP for teammates to hand back, with a sha256 manifest.
    zip_path = stage / f'{run_id}.zip'
    with zipfile.ZipFile(zip_path, mode='x', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as archive:
        for path in sorted(stage.iterdir()):
            if path.is_file() and path != zip_path:
                archive.write(path, arcname=path.name)
    stage.rename(final)
    return final


def run(settings: LabSettings, run_id: str) -> Path:
    if not run_id.startswith('lab_') or not all(c.isalnum() or c == '_' for c in run_id):
        raise ValueError('Invalid run ID')
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT_ROOT / run_id).exists() or (OUTPUT_ROOT / f'.pending_{run_id}').exists():
        raise FileExistsError('Run ID already exists')
    if settings.algorithm == 'dqn':
        from .dqn_lab import run_dqn
        return run_dqn(settings, run_id, root=OUTPUT_ROOT, emit=emit,
                       frame_stream_class=FrameStream)
    options = settings.training_options()
    variants = ('B0', 'B1', 'B2') if settings.policy == 'ALL' else (settings.policy,)
    viewer = FrameStream(settings.speed, frame_dt=options.frame_dt) if settings.visualize else None
    agents, rows, train_results, eval_rows, action_rows, results = {}, {}, {}, [], [], {}
    total = settings.episodes * len(variants)
    emit('started', variants=list(variants), episodes_per_policy=settings.episodes,
         total_train_episodes=total)
    for index, variant in enumerate(variants):
        emit('phase', phase='train', policy=variant, message=f'Training {variant}')

        def progress(_variant, episode, row, states, *, offset=index * settings.episodes):
            emit('progress', phase='train', policy=_variant, episode=episode,
                 total=settings.episodes, completed=offset + episode,
                 total_train_episodes=total, score=row['score'], lines=row['lines'],
                 reward=round(row['total_reward'], 6),
                 epsilon=row['epsilon'], states=states)

        agent, training, metrics = train_variant(
            options, variant=variant, viewer=viewer,
            watch_every=settings.watch_every, on_episode=progress)
        agents[variant], rows[variant], train_results[variant] = agent, training, metrics
        emit('phase', phase='eval', policy=variant, message=f'Evaluating {variant}')
        erows, arows, statistics = evaluate_variant(
            agent, options, variant=variant, episodes=options.eval_episodes,
            seed=options.eval_seed, protect_prior_eval=False,
            viewer=viewer, watch_episodes=1 if settings.visualize else 0)
        eval_rows.extend(erows)
        action_rows.extend(arows)
        results[variant] = statistics
        emit('eval_result', policy=variant, score=statistics['mean_score'],
             lines=statistics['mean_lines'], reward=statistics['mean_total_reward'])
    emit('phase', phase='export', policy='', message='Exporting models and ZIP')
    final = _save_artifacts(settings, run_id, agents, rows,
                            train_results, eval_rows, action_rows, results)
    emit('done', run_id=run_id, directory=str(final),
         zip=str(final / f'{run_id}.zip'), summary=results)
    return final


def main():
    parser = argparse.ArgumentParser(description='In-game AI Training Lab child worker')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    try:
        data = json.loads(args.config)
        if not isinstance(data, dict):
            raise ValueError('config must be an object')
        settings = LabSettings(**data)
        run(settings, args.run_id)
    except Exception as exc:
        emit('error', message=f'{type(exc).__name__}: {exc}')
        raise SystemExit(1)


if __name__ == '__main__':
    main()
