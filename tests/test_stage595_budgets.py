"""Extended Training Lab budget regressions; never run an extreme-size experiment."""
import csv
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from rl.dqn_config import DQNOptions, dqn_options_from_saved
from rl.env import TetrisEnv
from rl.lab_archives import import_lab_zip, read_verified_archive
from rl.limits import DEFAULT_LAB_EPISODE_STEPS, MAX_LAB_EPISODE_STEPS, MAX_TRAIN_EPISODES
from rl.training_lab_core import LabSettings


class ExtendedBudgetTests(unittest.TestCase):
    def test_defaults_and_gui_boundaries_for_both_algorithms(self):
        self.assertEqual(DEFAULT_LAB_EPISODE_STEPS, 100_000)
        self.assertEqual(MAX_LAB_EPISODE_STEPS, 100_000)
        self.assertEqual(MAX_TRAIN_EPISODES, 10_000_000)
        for algorithm in ('q_learning', 'dqn'):
            default = LabSettings(algorithm=algorithm)
            self.assertEqual(default.max_steps, 100_000)
            values = asdict(default)
            values.update(episodes='10000000', eval_seed='20000000',
                          epsilon_decay_episodes='', max_steps='100000')
            for cap in (1, 3000, 3001, 10_000, 100_000):
                with self.subTest(algorithm=algorithm, cap=cap):
                    values['max_steps'] = str(cap)
                    cfg = LabSettings.from_gui(values, policy='Q',
                                               visualize=False, algorithm=algorithm)
                    opt = cfg.dqn_options() if algorithm == 'dqn' else cfg.training_options()
                    self.assertEqual(opt.episodes, 10_000_000)
                    self.assertEqual(opt.epsilon_decay_episodes, 7_000_000)
                    self.assertEqual(opt.max_steps, cap)
                    self.assertEqual(LabSettings(**asdict(cfg)), cfg)
            for cap in ('0', '-1', '100001', 'True', '1.5', ''):
                values['max_steps'] = cap
                with self.assertRaises(ValueError):
                    LabSettings.from_gui(values, policy='Q',
                                         visualize=False, algorithm=algorithm)
            for cap in (0, -1, True, 100_001, 1.5):
                with self.assertRaises(ValueError):
                    replace(default, max_steps=cap)
            # Existing defaults and explicitly set exploration parameters still work.
            default = replace(default, episodes=50_000,
                              epsilon_decay_episodes=7000, gamma=.999)
            opt = default.dqn_options() if algorithm == 'dqn' else default.training_options()
            self.assertEqual(opt.epsilon_decay_episodes, 7000)
            self.assertEqual(opt.gamma, .999)
            if algorithm == 'dqn':
                self.assertEqual(opt.dqn_buffer_size, 10_000)
                self.assertEqual(opt.dqn_lr, .001)
                self.assertEqual(opt.dqn_batch_size, 64)

    def test_old_saved_dqn_budget_preserved(self):
        options = DQNOptions(episodes=10_000, max_steps=3000,
                             dqn_lr=.0001, gamma=.999,
                             epsilon_decay_episodes=7000)
        self.assertEqual(dqn_options_from_saved(asdict(options)), options)

    def test_environment_crosses_original_cap_and_stops_only_at_new_cap(self):
        env = TetrisEnv(seed=42, max_steps=100_000)
        # Position the counter near each boundary without requiring a long-lived policy.
        env.steps = 2999
        _, _, terminated, truncated, _ = env.step('noop')
        self.assertFalse(terminated or truncated)
        self.assertEqual(env.steps, 3000)
        env.steps = 99_999
        _, _, terminated, truncated, info = env.step('noop')
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info['episode_steps'], 100_000)
        self.assertEqual(info['reward_terminal'], 0.0)
        # The historical small cap remains selectable.
        old = TetrisEnv(seed=42, max_steps=1)
        _, _, terminated, truncated, info = old.step('noop')
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info['reward_terminal'], 0.0)

    def _worker_roundtrip(self, algorithm):
        from rl import training_lab_worker as worker

        variant = 'DQN' if algorithm == 'dqn' else 'Q'
        filename = 'model_DQN.pt' if algorithm == 'dqn' else 'model_Q.json'
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            base = LabSettings(algorithm=algorithm, model_name='Budget test',
                               episodes=1, eval_episodes=1, visualize=False,
                               max_steps=1, dqn_device='cpu', dqn_hidden_size=64,
                               dqn_batch_size=4, dqn_buffer_size=128, dqn_warmup=4)
            with patch.object(worker, 'OUTPUT_ROOT', root):
                parent = worker.run(base, 'lab_budget_parent')
                old_hash = hashlib.sha256((parent / filename).read_bytes()).hexdigest()
                archive = parent / 'lab_budget_parent.zip'
                _, summary = read_verified_archive(archive)
                self.assertEqual(summary['training_config']['max_steps'], 1)
                self.assertEqual(summary['lab_config']['max_steps'], 1)
                for name in (f'train_episodes_{variant}.csv', 'evaluation_episodes.csv'):
                    with (parent / name).open() as stream:
                        row = next(csv.DictReader(stream))
                    self.assertEqual(int(row['steps']), 1)
                    self.assertEqual(row['terminated'], 'False')
                    self.assertEqual(row['truncated'], 'True')
                    self.assertEqual(float(row['reward_terminal']), 0.0)
                imported = import_lab_zip(archive, root=root)
                self.assertEqual(hashlib.sha256((imported / filename).read_bytes()).hexdigest(), old_hash)
                child = worker.run(replace(base, seed=43, max_steps=2,
                                           parent_run_id=imported.name, parent_variant=variant,
                                           epsilon_start=base.epsilon_end),
                                   'lab_budget_child')
                child_summary = json.loads((child / 'summary.json').read_text())
                self.assertEqual(child_summary['training_config']['max_steps'], 2)
                self.assertEqual(child_summary['continuation']['total_episodes'], 2)
                for name in (f'train_episodes_{variant}.csv', 'evaluation_episodes.csv'):
                    with (child / name).open() as stream:
                        row = next(csv.DictReader(stream))
                    self.assertEqual(int(row['steps']), 2)
                    self.assertEqual(row['truncated'], 'True')
                self.assertEqual(hashlib.sha256((imported / filename).read_bytes()).hexdigest(), old_hash)
                self.assertEqual(hashlib.sha256((parent / filename).read_bytes()).hexdigest(), old_hash)

    def test_q_worker_train_eval_import_and_continuation(self):
        self._worker_roundtrip('q_learning')

    @unittest.skipUnless(importlib.util.find_spec('torch') and
                         importlib.util.find_spec('numpy'), 'DQN dependencies unavailable')
    def test_dqn_worker_train_eval_import_and_continuation(self):
        self._worker_roundtrip('dqn')

    @unittest.skipUnless(importlib.util.find_spec('pygame'), 'pygame unavailable')
    def test_ui_exposes_step_budget_and_all_dqn_fields(self):
        from training_lab_views import FIELDS, DQN_FIELDS, DQN_ADVANCED_FIELDS
        q = [name for row in FIELDS for name, _ in row]
        dqn = [name for row in DQN_FIELDS+DQN_ADVANCED_FIELDS for name, _ in row]
        self.assertIn('max_steps', q)
        self.assertIn('max_steps', [name for row in DQN_FIELDS for name, _ in row])
        self.assertEqual(len(dqn), len(set(dqn)))
        self.assertIn('dqn_batch_size', dqn)


if __name__ == '__main__':
    unittest.main()
