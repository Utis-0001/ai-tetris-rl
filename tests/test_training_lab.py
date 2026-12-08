"""In-game Training Lab safe backend tests (do not require Pygame)."""
from __future__ import annotations

import csv
import io
import json
import queue
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout

from rl import training_lab_worker as worker
from rl.training_lab_core import (LabSettings, TrainingJob, make_run_id,
                                  validate_model_name, completed_lab_runs)
from rl.policy_variants import POLICIES
from rl.q_learning import QLearningAgent
from rl.run_policy_ablation import train_variant
from rl.run_q_learning import TrainingOptions


class TrainingLabConfigTests(unittest.TestCase):
    def test_defaults_allow_q_learning_in_game(self):
        opts = LabSettings()
        self.assertEqual(opts.policy, 'B0')
        self.assertEqual(opts.training_options().episodes, 200)
        self.assertTrue(opts.visualize)

    def test_ui_values_parse_and_validate(self):
        template = LabSettings()
        values = {key: str(value) for key, value in template.__dict__.items()
                  if key not in ('policy', 'visualize')}
        opts = LabSettings.from_gui(values, policy='ALL', visualize=False)
        self.assertEqual(opts.policy, 'ALL')
        self.assertEqual(opts.seed, 42)
        self.assertFalse(opts.visualize)
        values['alpha'] = 'NaN'
        with self.assertRaises(ValueError):
            LabSettings.from_gui(values, policy='B0', visualize=True)
        values['alpha'] = '0.15'
        values['seed'] = 'not an int'
        with self.assertRaises(ValueError):
            LabSettings.from_gui(values, policy='B0', visualize=True)

    def test_invalid_ranges_and_seed_overlap(self):
        for kwargs in (
            dict(policy='DQN'), dict(episodes=0), dict(episodes=100001),
            dict(eval_episodes=0), dict(alpha=0), dict(gamma=1.5),
            dict(epsilon_start=0.2, epsilon_end=0.4), dict(speed=0.0),
            dict(speed=float('nan')), dict(watch_every=0),
            dict(seed=100, eval_seed=101, episodes=10),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LabSettings(**kwargs)

    def test_model_name_and_algorithm_are_independent_from_advanced_policy(self):
        settings = LabSettings(algorithm='q_learning', model_name='Model Alpha', policy='B2')
        self.assertEqual(settings.algorithm, 'q_learning')
        self.assertEqual(settings.model_name, 'Model Alpha')
        self.assertEqual(settings.policy, 'B2')
        self.assertEqual(validate_model_name('新模型 01'), '新模型 01')
        for name in ('', ' ', ' name', 'name ', 'a/b', 'a\\b', 'x' * 41):
            with self.subTest(name=name), self.assertRaises(ValueError):
                LabSettings(model_name=name)
        dqn = LabSettings(algorithm='dqn', model_name='Test DQN')
        self.assertEqual(dqn.algorithm, 'dqn')
        self.assertEqual(dqn.dqn_options().dqn_hidden_size, 128)

    def test_model_creation_ui_requires_model_name(self):
        template = LabSettings()
        values = {key: str(value) for key, value in template.__dict__.items()
                  if key not in ('policy', 'visualize', 'algorithm', 'model_name')}
        with self.assertRaises(ValueError):
            LabSettings.from_gui(values, policy='B0', visualize=True,
                                 algorithm='q_learning', model_name='')
        valid = LabSettings.from_gui(values, policy='B0', visualize=True,
                                     algorithm='q_learning', model_name='A01')
        self.assertEqual(valid.model_name, 'A01')

    def test_empty_model_library_and_no_legacy_auto_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(completed_lab_runs(root), [])
            legacy = root / 'stage3_ql_A1'
            legacy.mkdir()
            (legacy / 'model.json').write_text('{}', encoding='utf-8')
            self.assertEqual(completed_lab_runs(root), [])
            suspicious = root / 'lab_bad'
            suspicious.mkdir()
            (suspicious / 'summary.json').write_text('"not a result"', encoding='utf-8')
            self.assertEqual(completed_lab_runs(root), [])

    def test_safe_generated_run_id(self):
        a, b = make_run_id(), make_run_id()
        self.assertNotEqual(a, b)
        self.assertTrue(a.startswith('lab_'))
        with self.assertRaises(ValueError):
            TrainingJob(LabSettings(), run_id='../data')
        with self.assertRaises(ValueError):
            TrainingJob(LabSettings(), run_id='lab_test/../data')

    def test_job_queue_does_not_block_if_many_frame_events(self):
        job = TrainingJob(LabSettings(), run_id='lab_test_123')
        for i in range(900):
            job._enqueue({'type': 'frame', 'episode': i})
        self.assertLessEqual(job.messages.qsize(), 512)
        self.assertEqual(job.poll()[-1]['episode'], 899)


class TrainingLabExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'training_outputs'
        self.root.mkdir()
        self.patch_root = patch.object(worker, 'OUTPUT_ROOT', self.root)
        self.patch_root.start()
        self.addCleanup(self.patch_root.stop)

    def test_one_policy_end_to_end_with_zip_and_loadable_model(self):
        opts = LabSettings(policy='B2', episodes=3, eval_episodes=2,
                           seed=42, eval_seed=400_000, visualize=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            result_dir = worker.run(opts, 'lab_test_one')
        self.assertEqual(result_dir, self.root / 'lab_test_one')
        self.assertFalse((self.root / '.pending_lab_test_one').exists())
        self.assertTrue((result_dir / 'model_B2.json').is_file())
        self.assertFalse((result_dir / 'model_B0.json').exists())
        self.assertTrue((result_dir / 'lab_test_one.zip').is_file())
        agent, model_settings = QLearningAgent.load(result_dir / 'model_B2.json')
        self.assertEqual(model_settings['policy_variant'], 'B2')
        self.assertGreater(agent.updates, 0)
        self.assertEqual(json.loads((result_dir / 'summary.json').read_text())['variants'], ['B2'])
        with zipfile.ZipFile(result_dir / 'lab_test_one.zip') as zf:
            self.assertIn('manifest.json', zf.namelist())
            self.assertIn('summary.json', zf.namelist())
            manifest = json.loads(zf.read('manifest.json'))
            self.assertEqual(manifest['schema'], 'ai-tetris-lab-results-v1')
        events = [json.loads(line.partition(' ')[2]) for line in buf.getvalue().splitlines()
                  if line.startswith('LAB_EVENT ')]
        self.assertTrue(any(event['type']=='progress' for event in events))
        self.assertTrue(any(event['type']=='done' for event in events))
        with self.assertRaises(FileExistsError):
            worker.run(opts, 'lab_test_one')

    def test_saved_model_catalog_contains_only_completed_lab_runs(self):
        settings = LabSettings(algorithm='q_learning', model_name='Teammate A - trial',
                               episodes=1, eval_episodes=1, visualize=False)
        with redirect_stdout(io.StringIO()):
            root = worker.run(settings, 'lab_test_catalog')
        catalog = completed_lab_runs(self.root)
        self.assertEqual(len(catalog), 1)
        self.assertEqual(catalog[0]['model_name'], 'Teammate A - trial')
        self.assertEqual(catalog[0]['algorithm'], 'q_learning')
        self.assertEqual(catalog[0]['folder'], root)
        summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['lab_config']['model_name'], 'Teammate A - trial')
        self.assertEqual(summary['lab_config']['algorithm'], 'q_learning')
        with zipfile.ZipFile(root / 'lab_test_catalog.zip') as zipped:
            exported = json.loads(zipped.read('summary.json'))
            self.assertEqual(exported['lab_config']['model_name'], 'Teammate A - trial')
        # Broken and incomplete training data must never be shown as a model.
        (self.root / 'lab_incomplete').mkdir()
        self.assertEqual(len(completed_lab_runs(self.root)), 1)

    def test_compare_all_has_three_models_matching_policy_names(self):
        opts = LabSettings(policy='ALL', episodes=1, eval_episodes=1,
                           seed=42, eval_seed=400_000, visualize=False)
        with redirect_stdout(io.StringIO()):
            root = worker.run(opts, 'lab_test_compare')
        self.assertEqual(tuple(json.loads((root / 'summary.json').read_text())['variants']), POLICIES)
        for variant in POLICIES:
            self.assertTrue((root / f'model_{variant}.json').exists())
            self.assertTrue((root / f'train_episodes_{variant}.csv').exists())
            agent, config = QLearningAgent.load(root / f'model_{variant}.json')
            self.assertEqual(config['policy_variant'], variant)
            self.assertGreater(agent.updates, 0)
        with (root / 'evaluation_episodes.csv').open(newline='') as f:
            self.assertEqual(len(list(csv.DictReader(f))), 3)

    def test_actual_training_frames_stream_without_pygame(self):
        opts = LabSettings(policy='B0', episodes=2, eval_episodes=1,
                           seed=42, eval_seed=400_000, speed=64, visualize=True,
                           watch_every=2)
        with redirect_stdout(io.StringIO()) as capture:
            worker.run(opts, 'lab_test_frames')
        events = [json.loads(line.partition(' ')[2]) for line in capture.getvalue().splitlines()
                  if line.startswith('LAB_EVENT ')]
        frames = [e for e in events if e['type']=='frame']
        self.assertGreater(len(frames), 0)
        self.assertEqual(len(frames[0]['board']), 20)
        self.assertEqual(len(frames[0]['board'][0]), 10)
        self.assertEqual(frames[0]['phase'], 'train')
        self.assertEqual(frames[0]['episode'], 1)

    def test_optional_training_callback_does_not_change_q_table(self):
        options = TrainingOptions(episodes=5, eval_episodes=2, seed=123,
                                  eval_seed=400_000)
        seen = []
        baseline, _, stats = train_variant(options, variant='B0')
        instrumented, _, traced_stats = train_variant(
            options, variant='B0', on_episode=lambda *args: seen.append(args))
        self.assertEqual(baseline.q_table, instrumented.q_table)
        self.assertEqual(baseline.updates, instrumented.updates)
        self.assertEqual(stats, traced_stats)
        self.assertEqual(len(seen), 5)


if __name__ == '__main__':
    unittest.main()

class TrainingLabScreenContractTests(unittest.TestCase):
    def test_lobby_integration_and_same_display_contract(self):
        root = Path(__file__).resolve().parents[1]
        main_source = (root / 'main.py').read_text(encoding='utf-8')
        ui_source = ((root / 'training_lab_ui.py').read_text(encoding='utf-8')
                     + (root / 'training_lab_views.py').read_text(encoding='utf-8'))
        self.assertIn("('AI Training Lab',self.open_training_lab)", main_source)
        self.assertIn("self.mode='training_lab'", main_source)
        self.assertIn("self.lab.update(dt)", main_source)
        self.assertIn("self.lab.draw()", main_source)
        self.assertNotIn('display.set_mode', ui_source)
        self.assertNotIn('rl.visualizer', ui_source)
        self.assertIn('self.lab.close()', main_source)
        self.assertIn("self.setup_page = 'library'", ui_source)
        self.assertIn('No trained models yet.', ui_source)
        self.assertIn('Create a model first.', ui_source)
        self.assertIn('DQN (Deep Q-Network)', ui_source)
        self.assertIn('Delete Model', ui_source)
        self.assertIn('CONFIRM ARCHIVE', ui_source)
        self.assertIn('Archived Models', ui_source)
        self.assertIn('ADVANCED Q-LEARNING STRATEGY', ui_source)
        self.assertIn('self.model_name', ui_source)

