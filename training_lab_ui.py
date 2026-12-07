"""Pygame Training Lab SCREEN rendered inside main.App's existing window.

The main window remains responsible for all Pygame events and drawing.
Learning runs in a headless child and streams REAL game frames via stdout.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import asdict
from pathlib import Path

import pygame

from config import COLS, ROWS
from renderer import BG, PANEL, TEXT, MUTED, GRID
from rl.training_lab_core import (LabSettings, TrainingJob, OUTPUT_ROOT,
                                  completed_lab_runs, validate_model_name)
from rl.lab_archives import (IMPORT_INBOX, EXPORT_ROOT, import_lab_zip,
                             export_lab_zip)
from rl.model_archive import archive_model, archived_models, restore_model
from training_lab_views import TrainingLabViews, ACCENT, GOLD

def game_snapshot(game, *, policy: str, phase: str, episode: int,
                  action: str, epsilon: float = 0.0) -> dict:
    obs = game.observation()
    return {
        'policy': policy, 'phase': phase, 'episode': episode,
        'action': action, 'epsilon': epsilon,
        'board': obs['board'], 'kind': obs['piece'],
        'active': list(game.cells()) if not game.game_over else [],
        'ghost': list(game.cells(y=game.ghost_y())) if not game.game_over else [],
        'hold': obs['hold'], 'next': obs['next'],
        'score': obs['score'], 'lines': obs['lines'], 'pieces': game.pieces,
        'game_over': game.game_over,
    }


class TrainingLabUI(TrainingLabViews):
    def __init__(self, app):
        self.app = app
        settings = LabSettings()
        self.values = {k: str(v) for k, v in asdict(settings).items()
                       if k not in ('policy', 'visualize', 'algorithm', 'model_name')}
        self.policy = settings.policy  # Advanced experiment strategy, not a model type.
        self.advanced = False
        self.setup_page = 'library'  # No model is selected or created at startup.
        self.catalog_page = 0
        self.model_name = ''
        self.algorithm = None
        self.composition = ''
        self.visualize = settings.visualize
        self.active_field = None
        self.input_rects: dict[str, pygame.Rect] = {}
        self.status = 'setup'
        self.job: TrainingJob | None = None
        self.last_frame: dict | None = None
        self.progress: dict = {}
        self.phase = ''
        self.info = ''
        self.err = ''
        self.result_dir: Path | None = None
        self.summary: dict | None = None
        self.stop_confirm = False
        self.delete_confirm = False
        self.replay_agent = None
        self.replay_env = None
        self.replay_rng = None
        self.replay_policy = None
        self.replay_seed = None
        self.replay_accumulator = 0.0

    def _text(self, text, x, y, *, color=TEXT, small=False, center=False):
        font = self.app.ui.small if small else self.app.ui.font
        if not small and self.app.ui.cjk_path and any(ord(ch) > 127 for ch in str(text)):
            font = self.app.ui.namefont
        self.app.text(str(text), x, y, color=color, font=font, center=center)

    def _button(self, label, x, y, w, h, action, *, disabled=False, selected=False):
        self.app.button(label, (x, y, w, h), action, disabled=disabled, selected=selected)

    def _focus(self, name=None):
        self.active_field = name
        self.composition = ''
        if name == 'model_name':
            pygame.key.start_text_input()
            pygame.key.set_text_input_rect(pygame.Rect(94, 232, 800, 44))
        else:
            pygame.key.stop_text_input()

    def handle_event(self, event) -> bool:
        """The main App still owns all mouse buttons and window events."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.status == 'setup':
                for name, rect in self.input_rects.items():
                    if rect.collidepoint(event.pos):
                        self._focus(name)
                        return True
                self._focus()
            return False
        if self.status == 'setup' and self.setup_page == 'new' and self.active_field == 'model_name':
            if event.type == pygame.TEXTINPUT:
                permitted = ''.join(ch for ch in event.text if ch.isprintable() and ch not in '/\\')
                self.model_name = (self.model_name + permitted)[:40]
                self.composition = ''
                return True
            if event.type == pygame.TEXTEDITING:
                self.composition = event.text
                return True
        if event.type == pygame.KEYDOWN:
            if self.status == 'setup' and self.active_field:
                if event.key in (pygame.K_ESCAPE, pygame.K_RETURN):
                    self._focus()
                elif event.key == pygame.K_TAB:
                    names = list(self.input_rects)
                    i = names.index(self.active_field)
                    self._focus(names[(i + 1) % len(names)])
                elif event.key == pygame.K_BACKSPACE:
                    if self.active_field == 'model_name':
                        self.model_name = self.model_name[:-1]
                    else:
                        self.values[self.active_field] = self.values[self.active_field][:-1]
                elif self.active_field != 'model_name' and event.unicode in '-+.0123456789' and event.unicode:
                    self.values[self.active_field] = (self.values[self.active_field] + event.unicode)[:18]
                return True
            if event.key == pygame.K_ESCAPE:
                if self.status == 'running':
                    self.info = 'Training active. Stop it explicitly before returning to Lobby.'
                elif self.status == 'replay':
                    self.stop_replay()
                elif self.status == 'setup':
                    self.back_setup()
                elif self.status == 'confirm_delete':
                    self.cancel_delete()
                else:
                    self.back()
                return True
        return False

    def create_new_model(self):
        """Create an unsaved configuration draft, not a trained model file."""
        self.setup_page = 'new'
        self.model_name = ''
        self.algorithm = None
        self.policy = 'B0'
        self.advanced = False
        self.values = {k: str(v) for k, v in asdict(LabSettings()).items()
                       if k not in ('policy', 'visualize', 'algorithm', 'model_name')}
        self.visualize = True
        self.err = ''
        self.info = ''
        self._focus()

    def choose_algorithm(self, name):
        if name in ('q_learning', 'dqn'):
            self.algorithm = name
            self._focus()
            self.err = ''

    def continue_new_model(self):
        try:
            self.model_name = validate_model_name(self.model_name)
        except ValueError as exc:
            self.err = str(exc)
            return
        if self.algorithm is None:
            self.err = 'Choose an algorithm first.'
            return
        self.setup_page = 'parameters'
        self._focus()
        self.err = ''
        if self.algorithm == 'dqn':
            self.info = 'DQN requires PyTorch. Start with a short test run.'

    def back_setup(self):
        if self.setup_page == 'library':
            self.back()
        else:
            self.setup_page = 'library'
            self._focus()
            self.err = ''
            self.info = ''

    def load_saved_run(self, folder: Path):
        """Open only a recognized, already-completed training run."""
        if self.job is not None and self.job.active:
            return
        try:
            catalog = completed_lab_runs(limit=1000)
            if folder not in [entry['folder'] for entry in catalog]:
                raise ValueError('The saved model is not in the verified result list')
            summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
            self.result_dir = folder
            self.summary = summary
            self.model_name = summary.get('lab_config', {}).get('model_name', '')
            self.algorithm = summary.get('lab_config', {}).get('algorithm', 'q_learning')
            self.status = 'done'
            self.info = f'Loaded {folder.name}'
            self.err = ''
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.err = f'Cannot load saved result: {exc}'

    def request_delete(self):
        """Require a separate confirmation screen before removing a saved model."""
        if self.status != 'done' or self.result_dir is None:
            self.err = 'Open a completed model first.'
            return
        if self.job is not None and self.job.active:
            self.err = 'Wait for training to finish before removing a model.'
            return
        self.delete_confirm = True
        self.status = 'confirm_delete'
        self.err = ''
        self.info = ''

    def cancel_delete(self):
        self.delete_confirm = False
        self.status = 'done'
        self.err = ''
        self.info = 'Model removal cancelled.'

    def confirm_delete(self):
        """Soft-delete only a model in the completed Training Lab catalog."""
        if self.status != 'confirm_delete' or not self.delete_confirm or self.result_dir is None:
            return
        if self.job is not None and self.job.active:
            self.err = 'Cannot remove a model during training.'
            return
        try:
            old_name = (self.summary or {}).get('lab_config', {}).get('model_name', 'Model')
            destination = archive_model(self.result_dir)
        except (OSError, ValueError) as exc:
            self.err = f'Archive failed: {exc}'
            return
        self.result_dir = None
        self.summary = None
        self.status = 'setup'
        self.setup_page = 'library'
        self.catalog_page = 0
        self.delete_confirm = False
        self.info = f'Archived {old_name}. Restore it from Archived Models.'
        self.err = ''
        self._focus()

    def show_archived(self):
        self._focus()
        self.catalog_page = 0
        self.setup_page = 'archive'
        self.err = ''
        self.info = ''

    def restore_archived(self, folder):
        try:
            restored = restore_model(folder)
            self.catalog_page = 0
            self.load_saved_run(restored)
            if self.status == 'done':
                self.info = f'Restored {restored.name}. Original archived copy moved back.'
        except (OSError, ValueError, TypeError) as exc:
            self.err = f'Restore failed: {exc}'

    def show_import(self):
        """Import controls live in the existing Pygame screen."""
        self._focus()
        self.setup_page = 'import'
        self.err = ''
        self.info = ''
        try:
            IMPORT_INBOX.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.err = f'Cannot open import inbox: {exc}'

    def import_archive(self, archive: Path):
        try:
            folder = import_lab_zip(archive)
            self.catalog_page = 0
            self.load_saved_run(folder)
            if self.status == 'done':
                self.info = f'Imported as {folder.name}. Original ZIP untouched.'
        except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
            self.err = f'Import failed: {exc}'

    def browse_import(self):
        """Use only the OS file picker; training UI remains within Pygame."""
        try:
            from tkinter import Tk, filedialog
            root = Tk()
            try:
                root.withdraw()
                root.attributes('-topmost', True)
                path = filedialog.askopenfilename(
                    parent=root, title='Select a Training Lab result ZIP',
                    filetypes=[('Training Lab ZIP', '*.zip')],
                    initialdir=str(IMPORT_INBOX))
            finally:
                root.destroy()
            if path:
                self.import_archive(Path(path))
        except Exception as exc:  # Native dialog may raise tkinter.TclError on some systems.
            self.err = f'File picker unavailable; copy ZIP into training_imports: {exc}'

    def open_import_folder(self):
        try:
            IMPORT_INBOX.mkdir(parents=True, exist_ok=True)
            os.startfile(str(IMPORT_INBOX))
        except (AttributeError, OSError) as exc:
            self.err = f'Open folder manually: {IMPORT_INBOX} ({exc})'

    def export_selected(self):
        if self.status != 'done' or self.result_dir is None:
            self.err = 'Open a completed model before exporting'
            return
        try:
            path = export_lab_zip(self.result_dir)
            self.info = f'Export saved: training_exports/{path.name}'
            self.err = ''
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.err = f'Export failed: {exc}'

    def open_export_folder(self):
        try:
            EXPORT_ROOT.mkdir(parents=True, exist_ok=True)
            os.startfile(str(EXPORT_ROOT))
        except (AttributeError, OSError) as exc:
            self.err = f'Open folder manually: {EXPORT_ROOT} ({exc})'

    def back(self):
        if self.job is not None and self.job.active:
            self.info = 'Stop training first; back is disabled during a run.'
            return
        self.replay_agent = None
        self.replay_env = None
        self._focus()
        self.app.lobby()

    def close(self):
        """Invoked by window quit; do not leave a training subprocess orphaned."""
        if self.job is not None and self.job.active:
            self.job.stop()

    def start(self):
        try:
            if self.setup_page != 'parameters' or self.algorithm not in ('q_learning','dqn'):
                raise ValueError('Create a supported model and open its parameters first')
            settings = LabSettings.from_gui(self.values,
                                            policy=self.policy,
                                            visualize=self.visualize,
                                            algorithm=self.algorithm,
                                            model_name=self.model_name)
            job = TrainingJob(settings)
            job.start()
        except (ValueError, OSError, RuntimeError) as exc:
            self.err = str(exc)
            return
        self._focus()
        self.job = job
        self.status = 'running'
        self.info = 'Training started. Preview shows actual sampled training episodes.'
        self.err = ''
        self.progress = {}
        self.phase = 'Starting training process'
        self.last_frame = None
        self.result_dir = None
        self.summary = None
        self.stop_confirm = False

    def stop(self):
        if self.job is None or not self.job.active:
            return
        if not self.stop_confirm:
            self.stop_confirm = True
            self.info = 'Click STOP again to cancel. Unfinished run will not be exported.'
            return
        self.job.stop()
        self.status = 'cancelled'
        self.stop_confirm = False
        self.info = 'Stopped. This unfinished run cannot be resumed. Saved models are unchanged.'

    def start_replay(self, policy):
        if self.result_dir is None or self.summary is None:
            return
        if policy not in self.summary.get('variants', []):
            return
        try:
            from rl.env import TetrisEnv
            from rl.q_learning import QLearningAgent
            from rl.run_policy_ablation import MODEL_CONFIG_KEY
            path = self.result_dir / (f'model_{policy}.pt' if policy=='DQN' else f'model_{policy}.json')
            if path.is_symlink() or path.resolve().parent != OUTPUT_ROOT.joinpath(self.result_dir.name).resolve():
                raise ValueError('Unsafe model path')
            if policy == 'DQN':
                from rl.dqn import DQNAgent
                from rl.dqn_config import dqn_options_from_saved
                config = self.summary['training_config']
                opt = dqn_options_from_saved(config)
                agent = DQNAgent.load(path,hidden_size=opt.dqn_hidden_size,device='cpu')
            else:
                agent, config = QLearningAgent.load(path)
                if config.get(MODEL_CONFIG_KEY) != policy:
                    raise ValueError('Model policy does not match chosen replay')
            seed = max(int(config['seed']) + int(config['episodes']),
                       int(config['eval_seed']) + int(config['eval_episodes'])) + 100_000
            env = TetrisEnv(frame_dt=float(config['frame_dt']),
                            max_steps=int(config['max_steps']))
            env.reset(seed=seed)
            self.replay_agent = agent
            self.replay_env = env
            self.replay_policy = policy
            self.replay_seed = seed
            self.replay_rng = random.Random(seed + 20_000_000)
            self.replay_accumulator = 0.0
            self.last_frame = game_snapshot(env.game, policy=policy, phase='replay',
                                            episode=1, action='noop')
            self.status = 'replay'
            self.info = f'Replaying {policy} without Q updates (Esc to return)'
            self.err = ''
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
            self.err = str(exc)

    def _tick_replay(self, dt):
        if self.replay_env is None or self.replay_agent is None:
            return
        from rl.policy_variants import choose_policy_action
        from rl.state_encoder import encode_state
        try:
            speed = float(self.values['speed'])
            if not 0.5 <= speed <= 64:
                speed = 8
        except ValueError:
            speed = 8
        self.replay_accumulator = min(3.0, self.replay_accumulator + dt * speed)
        steps = 0
        env = self.replay_env
        while self.replay_accumulator >= env.frame_dt and steps < 64:
            self.replay_accumulator -= env.frame_dt
            steps += 1
            if env._finished:
                self.replay_seed += 1
                env.reset(seed=self.replay_seed)
                self.replay_rng = random.Random(self.replay_seed + 20_000_000)
            obs = env.observation()
            if self.replay_policy == 'DQN':
                action = self.replay_agent.action(obs,epsilon=0.0,rng=self.replay_rng)
            else:
                action = choose_policy_action(self.replay_agent, encode_state(obs),
                                              policy=self.replay_policy,
                                              epsilon=0.0, rng=self.replay_rng,
                                              game=env.game)
            env.step(action)
            self.last_frame = game_snapshot(env.game, policy=self.replay_policy,
                                            phase='replay', episode=self.replay_seed,
                                            action=action)

    def update(self, dt):
        if self.status == 'replay':
            self._tick_replay(dt)
        if self.job is None or self.status != 'running':
            return
        for event in self.job.poll():
            typ = event.get('type')
            if typ == 'frame':
                self.last_frame = event
            elif typ == 'progress':
                self.progress = event
            elif typ == 'phase':
                self.phase = str(event.get('message', ''))
            elif typ == 'eval_result':
                self.info = (f"{event['policy']} score {event['score']:.1f} / "
                             f"lines {event['lines']:.3f} / reward {event['reward']:.3f}")
            elif typ == 'done':
                self.status = 'done'
                self.result_dir = self.job.output_dir
                self.info = f"Finished; saved as {self.job.run_id}"
                self._load_summary()
            elif typ == 'error':
                self.status = 'error'
                self.err = str(event.get('message', 'Worker error'))
        if (self.status == 'running' and self.job.returncode is not None
                and (self.job._reader is None or not self.job._reader.is_alive())
                and self.job.messages.empty()):
            # Wait for the reader to deliver all pending worker events first.
            if self.job.returncode == 0 and self.job.output_dir.is_dir():
                self.status = 'done'
                self.result_dir = self.job.output_dir
                self._load_summary()
            else:
                self.status = 'error'
                self.err = self.err or 'Training process exited before exporting results.'

    def _load_summary(self):
        if self.result_dir is None:
            return
        try:
            self.summary = json.loads((self.result_dir / 'summary.json').read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            self.err = f'Cannot read summary: {exc}'










    def reset_to_setup(self):
        if self.job is not None and self.job.active:
            return
        self.status = 'setup'
        self.setup_page = 'library'
        self.job = None
        self._focus()
        self.last_frame = None
        self.err = ''
        self.info = ''



    def stop_replay(self):
        self.status = 'done'
        self.replay_agent = None
        self.replay_env = None

