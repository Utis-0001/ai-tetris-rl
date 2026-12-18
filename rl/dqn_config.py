"""Validated DQN hyperparameters; intentionally imports no PyTorch or pygame."""
from __future__ import annotations
import math
from dataclasses import dataclass
from .limits import (MAX_TRAIN_EPISODES, MAX_LAB_EPISODE_STEPS,
                     default_epsilon_decay_episodes)

DQN_ENCODER = 'tetris-dqn-board-v3'
SUPPORTED_DQN_ENCODERS = (DQN_ENCODER,)

@dataclass(frozen=True)
class DQNOptions:
    episodes: int = 200
    eval_episodes: int = 30
    seed: int = 42
    eval_seed: int = 400_000
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int | None = None
    dqn_lr: float = 0.001
    dqn_batch_size: int = 64
    dqn_buffer_size: int = 10_000
    dqn_warmup: int = 200
    dqn_target_update: int = 250
    dqn_train_frequency: int = 4
    dqn_hidden_size: int = 128
    dqn_device: str = 'auto'
    max_steps: int = 3000
    frame_dt: float = 0.1

    def __post_init__(self):
        if self.epsilon_decay_episodes is None:
            object.__setattr__(self, 'epsilon_decay_episodes', default_epsilon_decay_episodes(self.episodes))
        for k, lo, hi in (
            ('episodes',1,MAX_TRAIN_EPISODES), ('eval_episodes',1,1000),
            ('epsilon_decay_episodes',1,MAX_TRAIN_EPISODES), ('dqn_batch_size',4,512),
            ('dqn_buffer_size',128,100000), ('dqn_warmup',4,100000),
            ('dqn_target_update',1,100000), ('dqn_train_frequency',1,1000),
            ('max_steps',1,MAX_LAB_EPISODE_STEPS),
        ):
            v=getattr(self,k)
            if type(v) is not int or not lo<=v<=hi:
                raise ValueError(f'{k} must be an integer from {lo} to {hi}')
        for k in ('seed', 'eval_seed'):
            if type(getattr(self,k)) is not int:
                raise ValueError(f'{k} must be integer')
        if self.dqn_hidden_size not in (64,128,256):
            raise ValueError('dqn_hidden_size must be 64, 128 or 256')
        if self.dqn_device not in ('auto', 'cpu', 'cuda'):
            raise ValueError('dqn_device must be auto, cpu or cuda')
        if self.dqn_batch_size>self.dqn_buffer_size or self.dqn_warmup>self.dqn_buffer_size:
            raise ValueError('Batch size and warmup cannot exceed replay buffer size')
        for k,lo,hi in (('gamma',0.,1.), ('epsilon_start',0.,1.),
                        ('epsilon_end',0.,1.), ('dqn_lr',1e-6,0.1), ('frame_dt',1e-6,.25)):
            v=getattr(self,k)
            if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:
                raise ValueError(f'{k} must be a finite number between {lo} and {hi}')
        if self.epsilon_start<self.epsilon_end:
            raise ValueError('epsilon_end must not exceed epsilon_start')
        if self.seed<=self.eval_seed+self.eval_episodes-1 and self.eval_seed<=self.seed+self.episodes-1:
            raise ValueError('Training and evaluation seed ranges overlap')

    def epsilon_at(self, episode_idx:int)->float:
        return self.epsilon_start+(self.epsilon_end-self.epsilon_start)*min(1.,episode_idx/self.epsilon_decay_episodes)


def dqn_options_from_saved(config: dict) -> DQNOptions:
    """Read Stage 5.1 result metadata without re-enabling checkpoint/resume.

    Only the legacy checkpoint interval is accepted and ignored. Other unknown
    keys still fail validation, so imported model metadata remains constrained.
    """
    if not isinstance(config, dict):
        raise ValueError('Saved DQN configuration must be an object')
    values = dict(config)
    if 'dqn_checkpoint_every' in values:
        old = values.pop('dqn_checkpoint_every')
        if type(old) is not int or not 1 <= old <= 10_000:
            raise ValueError('Invalid legacy checkpoint interval')
    return DQNOptions(**values)
