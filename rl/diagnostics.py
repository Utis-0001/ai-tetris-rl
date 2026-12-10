"""Stage 4A diagnostic observers for Stage 3 agents, with no learning updates.

Read-only evaluation probes. They do not alter Game, RewardConfig, Q-values,
agent RNG, action-selection policy, State Encoder, or training workflow.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .env import ACTIONS, RewardConfig
from .q_learning import QLearningAgent
from .state_encoder import encode_state

DIAGNOSTIC_VERSION = 'tetris-stage4a-diagnostics-v1'


def q_value_statistics(agent: QLearningAgent) -> dict[str, Any]:
    """Summary of stored values (including unvisited action slots as zeros)."""
    values = [v for row in agent.q_table.values() for v in row]
    if not values:
        return {"values": 0, "nonzero": 0, "positive": 0, "negative": 0,
                "mean": 0., "mean_absolute": 0., "min": 0., "max": 0.}
    return {
        'values': len(values),
        'nonzero': sum(v != 0. for v in values),
        'positive': sum(v > 0. for v in values),
        'negative': sum(v < 0. for v in values),
        'mean': round(statistics.fmean(values), 6),
        'mean_absolute': round(statistics.fmean(abs(v) for v in values), 6),
        'min': round(min(values), 6), 'max': round(max(values), 6),
    }


@dataclass
class EpisodeTracker:
    """Observe environment actions; decomposition is verified each step.

    The `unseen_state` fraction is for Q policy only, measured *before* an
    action. It is not a supervised-model generalization accuracy metric.
    """
    policy: str
    rewards: RewardConfig
    action_counts: Counter = field(default_factory=Counter)
    invalid_counts: Counter = field(default_factory=Counter)
    steps: int = 0
    total_reward: float = 0.0
    step_component: float = 0.0
    invalid_component: float = 0.0
    line_component: float = 0.0
    shaping_component: float = 0.0
    efficiency_component: float = 0.0
    discounted_efficiency: float = 0.0
    cycle_revisits: int = 0
    idle_no_progress_steps: int = 0
    discounted_reward: float = 0.0
    discounted_task_reward: float = 0.0
    discounted_shaping: float = 0.0
    terminal_component: float = 0.0
    discounted_terminal: float = 0.0
    lines_cleared: int = 0
    clear_events: int = 0
    locked: int = 0
    unknown_steps: int = 0
    tie_steps: int = 0
    max_holes: int = 0
    sum_holes: int = 0
    max_height_seen: int = 0
    sum_height: int = 0
    final_holes: int = 0
    final_height: int = 0

    def observe(self, action: str, *, reward: float, info: dict[str, Any],
                obs_after: dict[str, Any], terminated: bool,
                state_known: bool | None = None, greedy_tied: bool | None = None) -> None:
        if action not in ACTIONS:
            raise ValueError('unknown action in diagnostic')
        valid = info['valid_action']
        if type(valid) is not bool:
            raise ValueError('valid_action must be boolean')
        clears = info['lines_cleared']
        if type(clears) is not int or not 0 <= clears <= 4:
            raise ValueError('invalid line clear count')
        if type(terminated) is not bool:
            raise ValueError('terminated must be boolean')
        self.steps += 1
        self.action_counts[action] += 1
        if not valid:
            self.invalid_counts[action] += 1
        self.locked += info['pieces_locked']
        self.lines_cleared += clears
        if clears > 0:
            self.clear_events += 1
        self.step_component += self.rewards.step_penalty
        if not valid:
            self.invalid_component += self.rewards.invalid_action_penalty
        self.line_component += self.rewards.line_clear_rewards[clears]
        new_holes = info.get('new_holes', 0)
        if type(new_holes) is not int or new_holes < 0:
            raise ValueError('Invalid newly created holes count')
        shaping = info['reward_shaping']
        self.shaping_component += shaping
        discount = info['reward_gamma'] ** (self.steps - 1)
        self.discounted_reward += discount * reward
        self.discounted_task_reward += discount * (reward - shaping)
        self.discounted_shaping += discount * shaping
        efficiency = info['reward_efficiency']
        self.efficiency_component += efficiency
        self.discounted_efficiency += discount * efficiency
        self.cycle_revisits += info['cycle_revisit']
        self.idle_no_progress_steps += info['idle_no_progress']
        terminal = info['reward_terminal']
        if terminal != (self.rewards.game_over_penalty if terminated else 0.0):
            raise AssertionError("Terminal reward does not match termination")
        self.terminal_component += terminal
        self.discounted_terminal += discount * terminal
        self.total_reward += reward
        reconstructed = (self.step_component + self.invalid_component +
                         self.line_component + self.shaping_component + self.terminal_component + self.efficiency_component)
        if not math.isclose(self.total_reward, reconstructed, abs_tol=1e-7, rel_tol=1e-10):
            raise AssertionError('Reward changed or breakdown no longer matches environment')
        holes, height = obs_after['holes'], obs_after['aggregate_height']
        self.final_holes, self.final_height = holes, height
        self.sum_holes += holes
        self.sum_height += height
        self.max_holes = max(self.max_holes, holes)
        self.max_height_seen = max(self.max_height_seen, height)
        if state_known is not None:
            if type(state_known) is not bool:
                raise ValueError('state_known must be bool')
            self.unknown_steps += not state_known
        if greedy_tied is not None:
            if type(greedy_tied) is not bool:
                raise ValueError('greedy_tied must be bool')
            self.tie_steps += greedy_tied

    def row(self, episode: int, seed: int, game_score: int, game_lines: int,
            pieces: int, terminated: bool, truncated: bool) -> dict[str, Any]:
        if self.steps < 1:
            raise ValueError('No steps have been observed')
        row = {
            'policy': self.policy, 'episode': episode, 'environment_seed': seed,
            'score': game_score, 'lines': game_lines, 'pieces': pieces,
            'steps': self.steps, 'steps_per_piece': round(self.steps / pieces, 4) if pieces else None,
            'total_reward': round(self.total_reward, 6),
            'reward_step': round(self.step_component, 6),
            'reward_invalid': round(self.invalid_component, 6),
            'reward_lines': round(self.line_component, 6),
            'reward_shaping': round(self.shaping_component, 6),
            'reward_efficiency': round(self.efficiency_component, 6),
            'discounted_efficiency': round(self.discounted_efficiency, 6),
            'cycle_revisits': self.cycle_revisits,
            'idle_no_progress_steps': self.idle_no_progress_steps,
            'discounted_reward': round(self.discounted_reward, 6),
            'discounted_task_reward': round(self.discounted_task_reward, 6),
            'discounted_shaping': round(self.discounted_shaping, 6),
            'reward_terminal': round(self.terminal_component, 6),
            'discounted_terminal': round(self.discounted_terminal, 6),
            'invalid_actions': sum(self.invalid_counts.values()),
            'invalid_rate': round(sum(self.invalid_counts.values()) / self.steps, 6),
            'line_clear_events': self.clear_events,
            'line_clear_total': self.lines_cleared,
            'mean_holes': round(self.sum_holes / self.steps, 4),
            'max_holes': self.max_holes, 'final_holes': self.final_holes,
            'mean_aggregate_height': round(self.sum_height / self.steps, 4),
            'max_aggregate_height': self.max_height_seen,
            'final_aggregate_height': self.final_height,
            'unseen_state_steps': self.unknown_steps if self.policy == 'q_learning' else None,
            'unseen_state_rate': round(self.unknown_steps / self.steps, 6) if self.policy == 'q_learning' else None,
            'greedy_tied_steps': self.tie_steps if self.policy == 'q_learning' else None,
            'greedy_tied_rate': round(self.tie_steps / self.steps, 6) if self.policy == 'q_learning' else None,
            'terminated': terminated, 'truncated': truncated,
        }
        return row


def diagnostic_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Episode-averaged metrics; not to be confused with step-weighted rates."""
    if not rows:
        raise ValueError('No episodes')
    number_fields = ('score', 'lines', 'pieces', 'steps', 'total_reward',
                     'invalid_actions', 'invalid_rate', 'mean_holes',
                     'final_holes', 'mean_aggregate_height', 'final_aggregate_height')
    out = {'episodes': len(rows),
           'episodes_with_lines': sum(r['lines'] > 0 for r in rows),
           'terminated_count': sum(r['terminated'] for r in rows),
           'truncated_count': sum(r['truncated'] for r in rows)}
    for key in number_fields:
        out[key if key.startswith('mean_') else 'mean_' + key] = round(statistics.fmean(r[key] for r in rows), 4)
    ratios = [r['steps_per_piece'] for r in rows if r['steps_per_piece'] is not None]
    out['mean_steps_per_piece'] = round(statistics.fmean(ratios), 4) if ratios else None
    if rows[0]['policy'] == 'q_learning':
        out['mean_unseen_state_rate'] = round(statistics.fmean(r['unseen_state_rate'] for r in rows), 4)
        out['mean_greedy_tied_rate'] = round(statistics.fmean(r['greedy_tied_rate'] for r in rows), 4)
    return out


def q_state_probe(agent: QLearningAgent, obs: dict[str, Any]) -> tuple[bool, bool]:
    """Inspect knowledge/ties WITHOUT materializing a new Q-state."""
    state = encode_state(obs, version=agent.encoder_version)
    values = agent.q_table.get(state)
    if values is None:
        return False, True
    return True, sum(v == max(values) for v in values) > 1
