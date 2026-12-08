"""Stage 4B: reproducible B0/B1/B2 action-policy ablation for tabular Tetris.

Modes:
  replay: compare three inference policies against ONE Stage 3 model, no training.
  train:  train independent B0/B1/B2 models with matched settings/seeds.
  evaluate: load ONE Stage 4B model and evaluate its saved policy on new seeds.

No input models are altered; exports are opt-in to a NEW training_outputs subdir.
Optional Pygame display is lazy-loaded; no network or player data access.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .visualizer import Visualizer

from .diagnostics import EpisodeTracker, diagnostic_metrics
from .env import ACTIONS, TetrisEnv
from .policy_variants import POLICIES, choose_policy_action, legal_actions
from .q_learning import QLearningAgent
from .run_diagnostics import DIAG_FIELDS, _input_in_training_outputs
from .run_q_learning import (TRAIN_FIELDS, TrainingOptions, _disjoint_seed_ranges,
                             _episode_summary, _metrics, _output_directory)
from .state_encoder import ENCODER_VERSION, encode_state

STAGE4B_VERSION = 'tetris-stage4b-policy-ablation-v1'
EPISODE_FIELDS = ('variant',) + DIAG_FIELDS
ACTION_FIELDS = ('variant', 'action', 'count', 'percentage', 'invalid_count')
MODEL_CONFIG_KEY = 'policy_variant'


def _guard_eval_seeds(options: TrainingOptions, seed: int, episodes: int,
                      *, independent_of_prior_eval: bool = True) -> None:
    if type(episodes) is not int or not 1 <= episodes <= 10_000:
        raise ValueError('evaluation episodes must be an integer in 1..10000')
    if type(seed) is not int:
        raise ValueError('evaluation seed must be integer')
    if not _disjoint_seed_ranges(options.seed, options.episodes, seed, episodes):
        raise ValueError('Evaluation seed range overlaps training seed range')
    if independent_of_prior_eval and not _disjoint_seed_ranges(
            options.eval_seed, options.eval_episodes, seed, episodes):
        raise ValueError('Evaluation seed range overlaps prior model evaluation range')


def evaluate_variant(agent: QLearningAgent, options: TrainingOptions, *,
                     variant: str, episodes: int, seed: int,
                     protect_prior_eval: bool = True,
                     viewer: Visualizer | None = None, watch_episodes: int = 1,
                     rewards=None, piece_randomizer=None):
    """Read-only evaluation; one policy per fixed set of held-out seeds."""
    if variant not in POLICIES:
        raise ValueError('Unknown policy variant')
    _guard_eval_seeds(options, seed, episodes,
                      independent_of_prior_eval=protect_prior_eval)
    before_table = {key: values[:] for key, values in agent.q_table.items()}
    before_updates = agent.updates
    before_rng = agent.rng.getstate()
    env = TetrisEnv(max_steps=options.max_steps, frame_dt=options.frame_dt,
                    **({'rewards': rewards} if rewards is not None else {}),
                    **({'piece_randomizer': piece_randomizer} if piece_randomizer else {}))
    episode_rows: list[dict[str, Any]] = []
    actions: Counter[str] = Counter()
    invalid: Counter[str] = Counter()
    for index in range(episodes):
        env_seed = seed + index
        obs, _ = env.reset(seed=env_seed)
        # Match Stage 3 eval RNG, enabling exact B0 comparisons when desired.
        rng = random.Random(seed + 20_000_000 + index)
        tracker = EpisodeTracker(policy='q_learning', rewards=env.rewards)
        while True:
            state = encode_state(obs, version=agent.encoder_version)
            values = agent._values(state)
            eligible = legal_actions(env.game) if variant == 'B2' else ACTIONS
            max_value = max(values[ACTIONS.index(a)] for a in eligible)
            greedy_tied = sum(values[ACTIONS.index(a)] == max_value for a in eligible) > 1
            known = state in agent.q_table
            action = choose_policy_action(agent, state, policy=variant,
                                          epsilon=0.0, rng=rng, game=env.game)
            obs, reward, terminated, truncated, info = env.step(action)
            if viewer is not None and index < watch_episodes:
                viewer.show(env.game, policy=variant, phase="eval",
                            episode=index + 1, action=action)
            tracker.observe(action, reward=reward, info=info, obs_after=obs,
                            terminated=terminated, state_known=known,
                            greedy_tied=greedy_tied)
            if terminated or truncated:
                row = tracker.row(index + 1, env_seed, env.game.score,
                                  env.game.lines, env.game.pieces, terminated, truncated)
                episode_rows.append({'variant': variant, **row})
                actions.update(tracker.action_counts)
                invalid.update(tracker.invalid_counts)
                break
    if (before_table != agent.q_table or agent.updates != before_updates
            or agent.rng.getstate() != before_rng):
        raise AssertionError('Evaluation changed model state or training RNG')
    total_actions = sum(actions.values())
    action_rows = [
        {'variant': variant, 'action': action, 'count': actions[action],
         'percentage': round(100 * actions[action] / total_actions, 4),
         'invalid_count': invalid[action]}
        for action in ACTIONS
    ]
    metrics = diagnostic_metrics(episode_rows)
    metrics.update(
        variant=variant, q_table_states=len(agent.q_table), q_updates=agent.updates,
        noop_percentage=next(r['percentage'] for r in action_rows if r['action'] == 'noop'),
        drop_percentage=next(r['percentage'] for r in action_rows if r['action'] == 'drop'),
        invalid_hold_rate=(round(invalid['hold'] / actions['hold'], 4)
                           if actions['hold'] else None),
    )
    return episode_rows, action_rows, metrics


def train_variant(options: TrainingOptions, *, variant: str,
                  viewer: Visualizer | None = None, watch_every: int = 50,
                  on_episode=None, initial_agent=None,
                  rewards=None, piece_randomizer=None, episode_offset=0):
    """Train from scratch with one controlled policy intervention.

    B0 calls original Stage 3 choose_action/update, so it should reproduce
    the Stage 3 training trajectory under identical TrainingOptions.
    B2 masks BOTH behavior selection and next-state TD bootstrap.
    """
    if variant not in POLICIES:
        raise ValueError('Unknown policy variant')
    if type(watch_every) is not int or watch_every < 1:
        raise ValueError('watch_every must be a positive integer')
    env = TetrisEnv(max_steps=options.max_steps, frame_dt=options.frame_dt,
                    **({'rewards': rewards} if rewards is not None else {}),
                    **({'piece_randomizer': piece_randomizer} if piece_randomizer else {}))
    agent = initial_agent if initial_agent is not None else QLearningAgent(
        alpha=options.alpha, gamma=options.gamma, seed=options.seed + 10_000_000)
    if initial_agent is not None:
        # Finished models do not store RNG state; warm-start from a fresh seed.
        agent.alpha, agent.gamma = options.alpha, options.gamma
        agent.rng = random.Random(options.seed + 10_000_000)
    rows: list[dict[str, Any]] = []
    for index in range(options.episodes):
        env_seed = options.seed + index
        epsilon = options.epsilon_at(index)
        obs, _ = env.reset(seed=env_seed)
        total_reward = 0.0
        while True:
            state = encode_state(obs, version=agent.encoder_version)
            action = choose_policy_action(agent, state, policy=variant,
                                          epsilon=epsilon, game=env.game)
            obs, reward, terminated, truncated, _ = env.step(action)
            if viewer is not None and index % watch_every == 0:
                viewer.show(env.game, policy=variant, phase="train",
                            episode=index + 1, action=action, epsilon=epsilon)
            # B2 also changes the TD target to maximize only over legal actions.
            legal_next = (legal_actions(env.game) if variant == 'B2' and not terminated
                          else None)
            agent.update(state, action, reward,
                         encode_state(obs, version=agent.encoder_version),
                         terminated=terminated, next_allowed_actions=legal_next)
            total_reward += reward
            if terminated or truncated:
                row = _episode_summary(episode=episode_offset + index + 1, seed=env_seed, env=env,
                                       reward=total_reward, terminated=terminated,
                                       truncated=truncated)
                row.update(epsilon=round(epsilon, 6),
                           unique_states=len(agent.q_table), q_updates=agent.updates)
                rows.append(row)
                if on_episode is not None:
                    on_episode(variant, index + 1, row, len(agent.q_table))
                break
    result = _metrics(rows)
    return agent, rows, result


def compare_existing_model(agent: QLearningAgent, options: TrainingOptions, *,
                           episodes: int, seed: int,
                           viewer: Visualizer | None = None, watch_episodes: int = 1):
    """Inference-only comparison: same Q-table, different decision rules."""
    all_rows: list[dict[str, Any]] = []
    all_actions: list[dict[str, Any]] = []
    metrics: dict[str, dict[str, Any]] = {}
    for policy in POLICIES:
        rows, actions, result = evaluate_variant(
            agent, options, variant=policy, episodes=episodes, seed=seed,
            viewer=viewer, watch_episodes=watch_episodes)
        all_rows.extend(rows)
        all_actions.extend(actions)
        metrics[policy] = result
    return all_rows, all_actions, metrics


def compare_trained_models(options: TrainingOptions, *,
                           viewer: Visualizer | None = None,
                           watch_every: int = 50, watch_episodes: int = 1):
    """Train three independent Q-tables, then evaluate each on same seeds."""
    agents = {}
    training_rows = {}
    training_stats = {}
    all_eval_rows = []
    all_action_rows = []
    evaluation_stats = {}
    for policy in POLICIES:
        agent, train, stats = train_variant(options, variant=policy,
                                          viewer=viewer, watch_every=watch_every)
        agents[policy] = agent
        training_rows[policy] = train
        training_stats[policy] = stats
        rows, actions, metrics = evaluate_variant(
            agent, options, variant=policy, episodes=options.eval_episodes,
            seed=options.eval_seed, protect_prior_eval=False,
            viewer=viewer, watch_episodes=watch_episodes)
        all_eval_rows.extend(rows)
        all_action_rows.extend(actions)
        evaluation_stats[policy] = metrics
    return agents, training_rows, training_stats, all_eval_rows, all_action_rows, evaluation_stats


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export_results(out: str | Path, *, mode: str, summary: dict[str, Any],
                   eval_rows: list[dict[str, Any]],
                   action_rows: list[dict[str, Any]],
                   agents: dict[str, QLearningAgent] | None = None,
                   training_rows: dict[str, list[dict[str, Any]]] | None = None,
                   options: TrainingOptions | None = None) -> Path:
    """Creates new files only, and never touches original Stage 3/4A outputs."""
    dest = _output_directory(out)
    dest.mkdir(parents=True, exist_ok=False)
    _write_csv(dest / 'evaluation_episodes.csv', EPISODE_FIELDS, eval_rows)
    _write_csv(dest / 'action_counts.csv', ACTION_FIELDS, action_rows)
    if mode == 'train':
        if agents is None or training_rows is None or options is None:
            raise ValueError('train export requires all three models, rows and config')
        for variant in POLICIES:
            # Explicitly mark policy in model config: Stage 3's runner will
            # reject these models rather than accidentally use B0 behavior.
            agent_config = {**asdict(options), MODEL_CONFIG_KEY: variant}
            agents[variant].save(dest / f'model_{variant}.json',
                                 training_config=agent_config)
            _write_csv(dest / f'train_episodes_{variant}.csv',
                       TRAIN_FIELDS, training_rows[variant])
    with (dest / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    return dest


def _load_model(path: Path) -> tuple[QLearningAgent, TrainingOptions, str | None]:
    agent, config = QLearningAgent.load(path)
    config = dict(config)
    policy = config.pop(MODEL_CONFIG_KEY, None)
    if policy is not None and policy not in POLICIES:
        raise ValueError('Unknown policy variant in model')
    opts = TrainingOptions(**config)
    return agent, opts, policy


def main() -> None:
    parser = argparse.ArgumentParser(description='V0.4.0 Stage 4B: B0/B1/B2 policy ablation')
    parser.add_argument('--mode', choices=('replay', 'train', 'evaluate'), default='replay')
    parser.add_argument('--model', type=Path, default=None,
                        help='Input Stage 3 model (replay) or Stage 4B model (evaluate)')
    parser.add_argument('--episodes', type=int, default=50,
                        help='Episodes per policy for replay')
    parser.add_argument('--train-episodes', type=int, default=200,
                        help='Episodes per policy for train mode')
    parser.add_argument('--eval-episodes', type=int, default=30,
                        help='Episodes per policy for train/evaluate mode')
    parser.add_argument('--seed', type=int, default=42,
                        help='Training environment base seed')
    parser.add_argument('--eval-seed', type=int, default=400_000,
                        help='Base seed for held-out evaluation')
    parser.add_argument('--alpha', type=float, default=.15)
    parser.add_argument('--gamma', type=float, default=.95)
    parser.add_argument('--epsilon-start', type=float, default=1.)
    parser.add_argument('--epsilon-end', type=float, default=.05)
    parser.add_argument('--epsilon-decay-episodes', type=int, default=150)
    parser.add_argument('--max-steps', type=int, default=3000)
    parser.add_argument('--frame-dt', type=float, default=.1)
    parser.add_argument('--visualize', action='store_true',
                        help='Open accelerated pygame viewer; changes display timing only')
    parser.add_argument('--speed', type=float, default=8.,
                        help='Viewer playback speed 0.5x to 64x (default 8x)')
    parser.add_argument('--watch-every', type=int, default=50,
                        help='Visualize every Nth training episode per variant')
    parser.add_argument('--watch-episodes', type=int, default=1,
                        help='Visualize first N evaluation episodes per variant')
    parser.add_argument('--out', type=Path,
                        help='Optional NEW directory inside training_outputs/')
    args = parser.parse_args()
    viewer = None
    try:
        from .visualizer import visual_timing
        visual_timing(args.speed, args.frame_dt)
        if not 1 <= args.watch_every <= 1_000_000:
            raise ValueError("--watch-every must be 1..1000000")
        if not 0 <= args.watch_episodes <= 10_000:
            raise ValueError("--watch-episodes must be 0..10000")
        if args.out is not None:
            dest = _output_directory(args.out)
            if dest.exists():
                raise FileExistsError(f'Output directory already exists: {dest}')
        if args.mode in ('replay', 'evaluate'):
            if args.model is None:
                parser.error(f'--mode {args.mode} requires --model')
            model_path = _input_in_training_outputs(args.model, label='--model')
            agent, options, saved_variant = _load_model(model_path)
            if args.visualize:
                from .visualizer import Visualizer
                viewer = Visualizer(speed=args.speed, frame_dt=options.frame_dt)
            if args.mode == 'replay':
                if saved_variant is not None:
                    raise ValueError('Replay needs a Stage 3 model without policy_variant')
                eval_rows, action_rows, metrics = compare_existing_model(
                    agent, options, episodes=args.episodes, seed=args.eval_seed,
                    viewer=viewer, watch_episodes=args.watch_episodes)
            else:
                if saved_variant is None:
                    raise ValueError('Evaluate requires a Stage 4B model with policy_variant')
                eval_rows, action_rows, result = evaluate_variant(
                    agent, options, variant=saved_variant,
                    episodes=args.eval_episodes, seed=args.eval_seed,
                    viewer=viewer, watch_episodes=args.watch_episodes)
                metrics = {saved_variant: result}
            summary = {
                'experiment': STAGE4B_VERSION, 'mode': args.mode,
                'encoder': agent.encoder_version, 'model_filename': model_path.name,
                'training_config': asdict(options),
                'evaluation_seed': args.eval_seed,
                'episodes_per_policy': args.episodes if args.mode == 'replay' else args.eval_episodes,
                'results': metrics,
                'interpretation': ('inference_only_same_Q_table_not_retraining'
                                   if args.mode == 'replay' else 'separately_trained_model_evaluation'),
            }
            save_kwargs = dict(mode=args.mode, summary=summary,
                               eval_rows=eval_rows, action_rows=action_rows)
        else:
            if args.model is not None:
                parser.error('--model is not accepted in train mode')
            options = TrainingOptions(
                episodes=args.train_episodes, eval_episodes=args.eval_episodes,
                seed=args.seed, eval_seed=args.eval_seed,
                alpha=args.alpha, gamma=args.gamma,
                epsilon_start=args.epsilon_start, epsilon_end=args.epsilon_end,
                epsilon_decay_episodes=args.epsilon_decay_episodes,
                max_steps=args.max_steps, frame_dt=args.frame_dt)
            if options.episodes > 100_000:
                raise ValueError('Training episodes must be 1..100000 per policy')
            if args.visualize:
                from .visualizer import Visualizer
                viewer = Visualizer(speed=args.speed, frame_dt=options.frame_dt)
            (agents, trains, train_metrics,
             eval_rows, action_rows, metrics) = compare_trained_models(
                options, viewer=viewer, watch_every=args.watch_every,
                watch_episodes=args.watch_episodes)
            summary = {
                'experiment': STAGE4B_VERSION, 'mode': 'train',
                'encoder': ENCODER_VERSION, 'training_config': asdict(options),
                'evaluation_seed': options.eval_seed,
                'episodes_per_policy': options.eval_episodes,
                'train_results': train_metrics,
                'results': metrics,
                'interpretation': 'separate_training_per_variant_same_seeds_settings_reward',
            }
            save_kwargs = dict(mode='train', summary=summary,
                               eval_rows=eval_rows, action_rows=action_rows,
                               agents=agents, training_rows=trains, options=options)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if args.out is not None:
            directory = export_results(args.out, **save_kwargs)
            print(f'Results: {directory}')
    except (ValueError, TypeError, OSError, KeyError, MemoryError, FileExistsError, RuntimeError) as exc:
        parser.error(str(exc))
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == '__main__':
    main()
