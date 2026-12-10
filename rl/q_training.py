"""Current Q-Learning training and evaluation with legal action masking."""
from __future__ import annotations

import random
from collections import Counter
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .visualizer import Visualizer

from .diagnostics import EpisodeTracker, diagnostic_metrics
from .env import ACTIONS, TetrisEnv

from .q_learning import QLearningAgent
from .run_diagnostics import DIAG_FIELDS
from .run_q_learning import (TrainingOptions, _disjoint_seed_ranges,
                             _episode_summary, _metrics)
from .state_encoder import encode_state

Q_TRAINING_VERSION = 'tetris-stage593-q-learning-v3'
POLICIES = ('Q',)
def legal_actions(game): return game.legal_actions()
def choose_policy_action(agent, state, *, policy, epsilon=0.0, rng=None, game=None):
    if policy != 'Q' or game is None: raise ValueError('Current Q policy and game required')
    return agent.choose_action(state, epsilon=epsilon, rng=rng, allowed_actions=game.legal_actions())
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
    env = TetrisEnv(max_steps=options.max_steps, frame_dt=options.frame_dt, gamma=agent.gamma,
                    **({'rewards': rewards} if rewards is not None else {}),
                    **({'piece_randomizer': piece_randomizer} if piece_randomizer else {}))
    episode_rows: list[dict[str, Any]] = []
    actions: Counter[str] = Counter()
    invalid: Counter[str] = Counter()
    for index in range(episodes):
        env_seed = seed + index
        obs, _ = env.reset(seed=env_seed)
        # Keep evaluation action RNG separate from training.
        rng = random.Random(seed + 20_000_000 + index)
        tracker = EpisodeTracker(policy='q_learning', rewards=env.rewards)
        while True:
            state = encode_state(obs, version=agent.encoder_version)
            values = agent._values(state)
            eligible = legal_actions(env.game)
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
    """Train the current Q policy with legal masks for selection and TD target."""
    if variant not in POLICIES:
        raise ValueError('Unknown policy variant')
    if type(watch_every) is not int or watch_every < 1:
        raise ValueError('watch_every must be a positive integer')
    env = TetrisEnv(max_steps=options.max_steps, frame_dt=options.frame_dt, gamma=options.gamma,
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
            # Bootstrap only over legal next actions.
            legal_next = legal_actions(env.game) if not terminated else None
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
