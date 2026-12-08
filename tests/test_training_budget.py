"""Stage 5.3 correction: 100,000 means training EPISODES, not steps.

Keep the historical filename so applying a PATCH cannot leave an obsolete
budget test accidentally active on a teammate's machine.
"""
from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from rl import training_lab_worker as worker
from rl.dqn_config import DQNOptions
from rl.run_policy_ablation import train_variant
from rl.run_q_learning import TrainingOptions
from rl.training_lab_core import LabSettings


class TrainingEpisodesLimitTests(unittest.TestCase):
    def test_100000_training_episodes_accepted_for_q_and_dqn(self):
        for algorithm in ('q_learning', 'dqn'):
            with self.subTest(algorithm=algorithm):
                settings = LabSettings(algorithm=algorithm, episodes=100_000)
                self.assertEqual(settings.episodes, 100_000)
                self.assertEqual(settings.training_options().max_steps if algorithm == 'q_learning'
                                 else settings.dqn_options().max_steps, 3000)
                self.assertEqual(settings.training_options().episodes if algorithm == 'q_learning'
                                 else settings.dqn_options().episodes, 100_000)
        self.assertEqual(DQNOptions(episodes=100_000).episodes, 100_000)
        self.assertEqual(TrainingOptions(episodes=100_000).episodes, 100_000)

    def test_upper_bound_100001_rejected_and_bool_invalid(self):
        for algorithm in ('q_learning', 'dqn'):
            for value in (0, -1, 100_001, True, 1.5):
                with self.subTest(algorithm=algorithm, value=value), self.assertRaises(ValueError):
                    LabSettings(algorithm=algorithm, episodes=value)
        for value in (100_001, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                DQNOptions(episodes=value)

    def test_gui_episode_limits_and_no_step_budget(self):
        base = LabSettings()
        self.assertNotIn('total_train_steps', asdict(base))
        for algorithm in ('q_learning', 'dqn'):
            params = {key: str(value) for key, value in asdict(base).items()}
            params['episodes'] = '100000'
            settings = LabSettings.from_gui(params, policy='B0', visualize=False,
                                            algorithm=algorithm, model_name='Model X')
            self.assertEqual(settings.episodes, 100_000)
            params['episodes'] = '100001'
            with self.assertRaises(ValueError):
                LabSettings.from_gui(params, policy='B0', visualize=False,
                                     algorithm=algorithm, model_name='Model X')
        with self.assertRaises(TypeError):
            LabSettings(total_train_steps=100_000)

    def test_q_learning_training_is_episode_based(self):
        options = TrainingOptions(episodes=4, eval_episodes=1, max_steps=25,
                                  seed=42, eval_seed=400_000)
        _, rows, result = train_variant(options, variant='B0')
        self.assertEqual(len(rows), 4)
        self.assertEqual(result['episodes'], 4)
        self.assertTrue(all(0 < row['steps'] <= 25 for row in rows))
        self.assertNotIn('step_budget', result)
        self.assertNotIn('total_train_steps', result)

    def test_compare_runs_each_policy_for_selected_episodes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = LabSettings(policy='ALL', episodes=3, eval_episodes=1,
                                   visualize=False)
            with patch.object(worker, 'OUTPUT_ROOT', root), redirect_stdout(io.StringIO()):
                folder = worker.run(settings, 'lab_episode_cap_test')
            summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['lab_config']['episodes'], 3)
            self.assertNotIn('total_train_steps_budget', summary)
            self.assertNotIn('total_train_steps_used', summary)
            for variant in ('B0', 'B1', 'B2'):
                with (folder / f'train_episodes_{variant}.csv').open(
                        encoding='utf-8', newline='') as f:
                    records = list(csv.DictReader(f))
                self.assertEqual(len(records), 3)
            self.assertTrue((folder / 'lab_episode_cap_test.zip').is_file())

    def test_ui_mentions_episode_limit_not_step_budget(self):
        source = (Path(__file__).resolve().parents[1] / 'training_lab_views.py').read_text(encoding='utf-8')
        self.assertIn('Training episodes (max 100000)', source)
        self.assertNotIn('Total training steps', source)
        self.assertNotIn('step_budget', source)
