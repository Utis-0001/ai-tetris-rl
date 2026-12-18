"""Validated, GUI-neutral configuration and safe launcher for in-game Training Lab.

No pygame import.  The GUI only controls a subprocess; all learning runs in
that child and writes to a fresh path under training_outputs/.
"""
from __future__ import annotations

import json
import math
import os
import queue
import subprocess
import sys
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from .run_q_learning import TrainingOptions, _disjoint_seed_ranges
from .limits import (MAX_TRAIN_EPISODES, MAX_LAB_EPISODE_STEPS,
                     DEFAULT_LAB_EPISODE_STEPS, default_epsilon_decay_episodes)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / 'training_outputs'
POLICY_OPTIONS = ('Q',)
ALGORITHM_OPTIONS = ('q_learning', 'dqn')
LAB_EVENT_PREFIX = 'LAB_EVENT '


@dataclass(frozen=True)
class LabSettings:
    algorithm: str = 'q_learning'
    model_name: str = 'Q-Learning experiment'
    policy: str = 'Q'
    episodes: int = 200
    eval_episodes: int = 30
    alpha: float = 0.15
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int | None = None
    seed: int = 42
    eval_seed: int = 400_000
    visualize: bool = True
    speed: float = 8.0
    watch_every: int = 25
    dqn_lr: float = 0.001
    dqn_batch_size: int = 64
    dqn_buffer_size: int = 10_000
    dqn_warmup: int = 200
    dqn_target_update: int = 250
    dqn_train_frequency: int = 4
    dqn_hidden_size: int = 128
    dqn_device: str = 'auto'
    parent_run_id: str | None = None
    parent_variant: str | None = None
    max_steps: int = DEFAULT_LAB_EPISODE_STEPS

    def __post_init__(self):
        if self.algorithm not in ALGORITHM_OPTIONS:
            raise ValueError('Unknown training algorithm')
        validate_model_name(self.model_name)
        if (self.parent_run_id is None) != (self.parent_variant is None):
            raise ValueError('Both parent run and parent variant must be selected')
        if self.parent_run_id is not None:
            import re
            if (type(self.parent_run_id) is not str
                    or not re.fullmatch(r'lab_[A-Za-z0-9_]{1,100}', self.parent_run_id)
                    or self.parent_variant not in (('DQN',) if self.algorithm == 'dqn' else ('Q',))
                    or self.policy != 'Q'):
                raise ValueError('Invalid continuation model selection')
        if self.policy not in POLICY_OPTIONS:
            raise ValueError('Only the current Q-Learning policy is supported')
        if type(self.episodes) is not int or not 1 <= self.episodes <= MAX_TRAIN_EPISODES:
            raise ValueError(f'Training episodes must be 1..{MAX_TRAIN_EPISODES} per policy')
        if type(self.max_steps) is not int or not 1 <= self.max_steps <= MAX_LAB_EPISODE_STEPS:
            raise ValueError(f'Steps per episode must be 1..{MAX_LAB_EPISODE_STEPS}')
        if type(self.eval_episodes) is not int or not 1 <= self.eval_episodes <= 1000:
            raise ValueError('Evaluation episodes must be 1..1000 per policy')
        if type(self.watch_every) is not int or not 1 <= self.watch_every <= 10_000:
            raise ValueError('Watch every N episodes must be 1..10000')
        if type(self.visualize) is not bool:
            raise ValueError('Visualize must be true or false')
        if type(self.speed) not in (int, float) or not math.isfinite(self.speed) or not 0.5 <= self.speed <= 64:
            raise ValueError('Speed must be from 0.5x to 64x')
        if self.epsilon_decay_episodes is None:
            object.__setattr__(self, 'epsilon_decay_episodes', default_epsilon_decay_episodes(self.episodes))
        options = self.training_options() if self.algorithm == 'q_learning' else self.dqn_options()
        if not _disjoint_seed_ranges(options.seed, options.episodes,
                                     options.eval_seed, options.eval_episodes):
            raise ValueError('Training and evaluation seed ranges overlap')

    def training_options(self) -> TrainingOptions:
        return TrainingOptions(
            episodes=self.episodes, eval_episodes=self.eval_episodes,
            seed=self.seed, eval_seed=self.eval_seed, alpha=self.alpha,
            gamma=self.gamma, epsilon_start=self.epsilon_start,
            epsilon_end=self.epsilon_end,
            epsilon_decay_episodes=self.epsilon_decay_episodes,
            max_steps=self.max_steps, frame_dt=0.1)

    def dqn_options(self):
        from .dqn_config import DQNOptions
        return DQNOptions(
            episodes=self.episodes,eval_episodes=self.eval_episodes,
            seed=self.seed,eval_seed=self.eval_seed,
            gamma=self.gamma,epsilon_start=self.epsilon_start,
            epsilon_end=self.epsilon_end,
            epsilon_decay_episodes=self.epsilon_decay_episodes,
            dqn_lr=self.dqn_lr,dqn_batch_size=self.dqn_batch_size,
            dqn_buffer_size=self.dqn_buffer_size,dqn_warmup=self.dqn_warmup,
            dqn_target_update=self.dqn_target_update,
            dqn_train_frequency=self.dqn_train_frequency,
            dqn_hidden_size=self.dqn_hidden_size,dqn_device=self.dqn_device,
            max_steps=self.max_steps,frame_dt=0.1)

    @classmethod
    def from_gui(cls, values: dict, *, policy: str, visualize: bool,
                 algorithm: str = 'q_learning', model_name: str = 'Q-Learning experiment',
                 parent_run_id: str | None = None, parent_variant: str | None = None):
        ints = ('episodes', 'eval_episodes', 'epsilon_decay_episodes',
                'seed', 'eval_seed', 'watch_every', 'max_steps') + (('dqn_batch_size','dqn_buffer_size',
                'dqn_warmup','dqn_target_update','dqn_train_frequency','dqn_hidden_size')
                if algorithm == 'dqn' else ())
        floats = ('gamma', 'epsilon_start', 'epsilon_end', 'speed') + (('dqn_lr',) if algorithm == 'dqn' else ('alpha',))
        params = {}
        for name in ints:
            raw = str(values[name]).strip()
            if name == 'epsilon_decay_episodes' and not raw:
                params[name] = None
                continue
            if not raw or not raw.lstrip('-').isdigit():
                raise ValueError(f'{name} must be an integer')
            params[name] = int(raw)
        for name in floats:
            raw = str(values[name]).strip()
            try:
                params[name] = float(raw)
            except (ValueError, OverflowError):
                raise ValueError(f'{name} must be a number') from None
        if algorithm == 'dqn':
            params['dqn_device'] = str(values.get('dqn_device', 'auto'))
        return cls(algorithm=algorithm, model_name=validate_model_name(model_name),
                   policy=policy, visualize=visualize,
                   parent_run_id=parent_run_id, parent_variant=parent_variant, **params)


def validate_model_name(name: str) -> str:
    """Human-readable display name; never used as a path or filename."""
    if not isinstance(name, str) or not name or name != name.strip() or len(name) > 40:
        raise ValueError('Model name must have 1-40 characters with no outer whitespace')
    if any(not char.isprintable() or char in '/\\' for char in name):
        raise ValueError('Model name contains invalid characters')
    return name


def completed_lab_runs(root: Path = OUTPUT_ROOT, *, limit: int = 6) -> list[dict]:
    """Discover only previously finished Lab runs; never synthesize a model entry.

    Earlier Stage 3 and Stage 4A research models are intentionally not imported.
    """
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError('Invalid result list limit')
    if not root.exists():
        return []
    runs = []
    for folder in sorted(root.glob('lab_*'), reverse=True):
        if len(runs) >= limit:
            break
        if folder.is_symlink() or not folder.is_dir() or folder.resolve().parent != root.resolve():
            continue
        summary_path = folder / 'summary.json'
        try:
            if summary_path.is_symlink() or not summary_path.is_file() or summary_path.stat().st_size > 256_000:
                continue
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
            if not isinstance(summary, dict) or summary.get('interface') != 'in_game_training_lab_v1':
                continue
            lab_config = summary.get('lab_config') or {}
            algorithm = lab_config.get('algorithm', 'q_learning')
            if algorithm not in ALGORITHM_OPTIONS:
                continue
            name = lab_config.get('model_name') or 'Earlier Training Lab run'
            if not isinstance(name, str) or len(name) > 40 or not name.strip():
                continue
            variants = summary.get('variants', [])
            if not isinstance(variants, list) or variants not in (['Q'], ['DQN']):
                continue
            from .env import REWARD_VERSION
            from .state_encoder import ENCODER_VERSION
            from .dqn_config import DQN_ENCODER
            if (summary.get('encoder') != (DQN_ENCODER if algorithm == 'dqn' else ENCODER_VERSION)
                    or summary.get('runtime', {}).get('reward_version') != REWARD_VERSION):
                continue
            if not all((folder / (f'model_DQN.pt' if v == 'DQN' else f'model_{v}.json')).is_file() for v in variants):
                continue
            runs.append({'folder': folder, 'model_name': name, 'algorithm': algorithm, 'variants': variants})
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    return runs


def make_run_id() -> str:
    return f"lab_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


class TrainingJob:
    """Nonblocking child process; drains stdout on a daemon reader thread.

    No shell, no filesystem write outside a newly named training_outputs run,
    no implicit deletion.  Closing the game terminates only this child.
    """
    def __init__(self, settings: LabSettings, *, run_id: str | None = None):
        self.settings = settings
        self.run_id = run_id or make_run_id()
        if not self.run_id.startswith('lab_') or not all(c.isalnum() or c == '_' for c in self.run_id):
            raise ValueError('Unsafe run id')
        self.output_dir = OUTPUT_ROOT / self.run_id
        self.messages: queue.Queue[dict] = queue.Queue(maxsize=512)
        self.log_tail: list[str] = []
        self.returncode: int | None = None
        self.last_event: dict | None = None
        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None

    def start(self):
        if self._proc is not None:
            raise RuntimeError('Training job already started')
        stage = OUTPUT_ROOT / f'.pending_{self.run_id}'
        if self.output_dir.exists():
            raise FileExistsError('Completed training run already exists')
        if stage.exists():
            raise FileExistsError('Training run directory already exists')
        OUTPUT_ROOT.mkdir(exist_ok=True)
        cmd = [sys.executable, '-u', '-m', 'rl.training_lab_worker',
               '--run-id', self.run_id,
               '--config', json.dumps(asdict(self.settings), separators=(',', ':'))]
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding='utf-8', errors='replace', bufsize=1,
                                creationflags=flags)
        self._proc = proc
        self._reader = threading.Thread(target=self._read_output, daemon=True)
        self._reader.start()

    def _enqueue(self, item: dict):
        try:
            self.messages.put_nowait(item)
        except queue.Full:
            try:
                self.messages.get_nowait()
            except queue.Empty:
                pass
            self.messages.put_nowait(item)

    def _read_output(self):
        assert self._proc is not None and self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                if line.startswith(LAB_EVENT_PREFIX):
                    try:
                        event = json.loads(line[len(LAB_EVENT_PREFIX):])
                        if isinstance(event, dict):
                            self._enqueue(event)
                    except (json.JSONDecodeError, ValueError):
                        self._enqueue({'type': 'log', 'message': 'Malformed worker event'})
                else:
                    self._enqueue({'type': 'log', 'message': line.strip()[:240]})
        finally:
            self._proc.stdout.close()

    def poll(self) -> list[dict]:
        events = []
        while len(events) < 1000:
            try:
                event = self.messages.get_nowait()
            except queue.Empty:
                break
            events.append(event)
            self.last_event = event
            if event.get('type') == 'log':
                self.log_tail = (self.log_tail + [str(event.get('message', ''))])[-5:]
        if self._proc is not None:
            self.returncode = self._proc.poll()
        return events

    @property
    def active(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def stop(self):
        """Explicit cancel/quit: stop this worker, never delete older data."""
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2)
        if self._proc is not None:
            self.returncode = self._proc.poll()
