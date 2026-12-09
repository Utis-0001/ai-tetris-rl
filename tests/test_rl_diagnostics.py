"""Stage 4A diagnostics regression tests, no Pygame, no user data access."""

import csv
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rl.diagnostics import (EpisodeTracker, diagnostic_metrics, q_state_probe,
                            q_value_statistics)
from rl.env import ACTIONS, RewardConfig, TetrisEnv
from rl.q_learning import QLearningAgent
from rl.run_diagnostics import (ACTION_FIELDS, CURVE_FIELDS, DIAG_FIELDS,
    _input_in_training_outputs, export_diagnostics, read_training_curve,
    render_learning_curve, run_diagnostics)
from rl.run_q_learning import TrainingOptions, evaluate_policy, train_q_learning


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.options = TrainingOptions(episodes=3, eval_episodes=2, seed=41,
                                      eval_seed=100_000, max_steps=125,
                                      epsilon_decay_episodes=2)
        self.agent, self.train_rows, _ = train_q_learning(self.options)

    def test_decomposition_with_step_invalid_and_topout(self):
        config = RewardConfig.r0()
        tracker = EpisodeTracker('q_learning', config)
        obs = TetrisEnv(seed=1).observation()
        info = {'valid_action': False, 'lines_cleared': 0, 'pieces_locked': 0}
        reward = config.step_penalty + config.invalid_action_penalty + config.game_over_penalty
        tracker.observe('hold', reward=reward, info=info, obs_after=obs,
                        terminated=True, state_known=False, greedy_tied=True)
        row = tracker.row(1, 1, 0, 0, 0, True, False)
        self.assertEqual(row['total_reward'], round(reward, 6))
        self.assertEqual(row['reward_terminal'], -10)
        self.assertEqual(row['invalid_actions'], 1)
        self.assertEqual(row['unseen_state_rate'], 1.)
        self.assertIsNone(row['steps_per_piece'])

    def test_line_clear_reward_accounting_and_guard(self):
        tracker = EpisodeTracker('random_weighted', RewardConfig.r0())
        obs = TetrisEnv(seed=3).observation()
        tracker.observe('drop', reward=10.49,
                        info={'valid_action': True, 'lines_cleared': 1, 'pieces_locked': 1},
                        obs_after=obs, terminated=False)
        self.assertEqual(tracker.line_component, 10)
        with self.assertRaises(AssertionError):
            tracker.observe('noop', reward=999.,
                            info={'valid_action': True, 'lines_cleared': 0, 'pieces_locked': 0},
                            obs_after=obs, terminated=False)

    def test_probe_is_read_only(self):
        obs = TetrisEnv(seed=9).observation()
        self.assertEqual(q_state_probe(self.agent, obs),
                         q_state_probe(self.agent, obs))
        before = {k: v[:] for k, v in self.agent.q_table.items()}
        q_state_probe(self.agent, obs)
        self.assertEqual(self.agent.q_table, before)

    def test_q_value_statistics_empty_and_nonempty(self):
        empty = QLearningAgent()
        self.assertEqual(q_value_statistics(empty)['values'], 0)
        stats = q_value_statistics(self.agent)
        self.assertEqual(stats['values'], len(self.agent.q_table) * len(ACTIONS))
        self.assertGreaterEqual(stats['max'], stats['min'])

    def test_diagnosis_reproducibility_and_model_unchanged(self):
        values_before = {key: row[:] for key, row in self.agent.q_table.items()}
        rng_before = self.agent.rng.getstate()
        result = run_diagnostics(self.agent, self.options, episodes=3, seed=300_000)
        again = run_diagnostics(self.agent, self.options, episodes=3, seed=300_000)
        self.assertEqual(result, again)
        rows, actions, summary = result
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(actions), len(ACTIONS) * 2)
        self.assertEqual([r['environment_seed'] for r in rows[:3]],
                         [r['environment_seed'] for r in rows[3:]])
        self.assertEqual(self.agent.q_table, values_before)
        self.assertEqual(self.agent.rng.getstate(), rng_before)
        self.assertEqual(summary['q_updates_before_after'], [self.agent.updates, self.agent.updates])
        self.assertAlmostEqual(sum(a['percentage'] for a in actions[:8]), 100., places=2)
        self.assertAlmostEqual(sum(a['percentage'] for a in actions[8:]), 100., places=2)

    def test_diagnosis_reproduces_stage3_evaluation(self):
        rows, _, summary = run_diagnostics(self.agent, self.options, episodes=2, seed=200_000)
        old_q, _ = evaluate_policy(self.agent, episodes=2, seed=200_000,
                                   max_steps=self.options.max_steps, frame_dt=self.options.frame_dt)
        old_random, _ = evaluate_policy(self.agent, episodes=2, seed=200_000,
                                        max_steps=self.options.max_steps,
                                        frame_dt=self.options.frame_dt, baseline=True)
        keys = ('score', 'lines', 'pieces', 'steps', 'total_reward', 'terminated', 'truncated')
        for new, old in zip(rows[:2], old_q):
            self.assertEqual({k: new[k] for k in keys}, {k: old[k] for k in keys})
        for new, old in zip(rows[2:], old_random):
            self.assertEqual({k: new[k] for k in keys}, {k: old[k] for k in keys})
        self.assertEqual(summary['q_learning']['mean_score'],
                         round(sum(x['score'] for x in old_q) / 2, 4))

    def test_disjoint_seed_requirements(self):
        for bad_seed in (41, 42, 43, 100_000, 100_001):
            with self.subTest(seed=bad_seed), self.assertRaises(ValueError):
                run_diagnostics(self.agent, self.options, episodes=2, seed=bad_seed)
        with self.assertRaises(ValueError):
            run_diagnostics(self.agent, self.options, episodes=True)

    def test_curve_binning_and_svg(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'train_episodes.csv'
            with path.open('w', encoding='utf-8', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=('episode', 'score', 'lines', 'total_reward', 'steps'))
                writer.writeheader()
                for i in range(1, 6):
                    writer.writerow({'episode': i, 'score': i * 10, 'lines': i % 2,
                                     'total_reward': -i, 'steps': 50+i})
            curve = read_training_curve(path, window=2)
            self.assertEqual(len(curve), 3)
            self.assertEqual(curve[-1]['episode_end'], 5)
            self.assertEqual(curve[0]['mean_score'], 15.)
            self.assertEqual(curve[0]['episodes_with_lines'], 1)
            svg = render_learning_curve(curve)
            self.assertIn('<svg', svg)
            self.assertIn('Mean cleared lines', svg)

    def test_malformed_training_csv_and_empty(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'training.csv'
            path.write_text('episode,score,lines,total_reward,steps\n1,NaN,0,0,10\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_training_curve(path)
            path.write_text('episode,score,lines,total_reward,steps\n3,12,0,0,10\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_training_curve(path)
            path.write_text('episode,score,lines,total_reward,steps\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_training_curve(path)
            with self.assertRaises(ValueError):
                read_training_curve(path, window=0)

    def test_safe_output_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / 'training_outputs'
            train.mkdir()
            source = train / 'stage3_test'
            source.mkdir()
            model = source / 'model.json'
            self.agent.save(model, training_config=vars(self.options))
            training_csv = source / 'train_episodes.csv'
            with training_csv.open('w', encoding='utf-8', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=('episode', 'score', 'lines', 'total_reward', 'steps'))
                writer.writeheader()
                for x in self.train_rows:
                    writer.writerow({key: x[key] for key in ('episode', 'score', 'lines', 'total_reward', 'steps')})
            with patch('rl.run_diagnostics.__file__', str(root / 'rl' / 'run_diagnostics.py')):
                self.assertEqual(_input_in_training_outputs(model, label='model'), model)
                with self.assertRaises(ValueError):
                    _input_in_training_outputs(root / 'data' / 'secret.json', label='model')
                with self.assertRaises(ValueError):
                    _input_in_training_outputs(root / 'README.md', label='model')
                curves = read_training_curve(training_csv, window=2)
                rows, actions, summary = run_diagnostics(self.agent, self.options,
                                                          episodes=1, seed=300_000)
                with patch('rl.run_q_learning.__file__', str(root / 'rl' / 'run_q_learning.py')):
                    dest = export_diagnostics(train / 'stage4a_test', rows=rows, actions=actions,
                                              summary=summary, curve=curves)
                    self.assertTrue((dest / 'learning_curve.svg').exists())
                    self.assertEqual(len(list(dest.iterdir())), 5)
                    with (dest / 'diagnostic_episodes.csv').open(encoding='utf-8') as diagnostic_file:
                        self.assertEqual(len(list(csv.DictReader(diagnostic_file))), 2)
                    with self.assertRaises(FileExistsError):
                        export_diagnostics(dest, rows=rows, actions=actions,
                                           summary=summary, curve=curves)
                    with self.assertRaises(ValueError):
                        export_diagnostics(root / 'data' / 'nope', rows=rows, actions=actions,
                                           summary=summary, curve=curves)

    def test_metrics_and_reward_sum(self):
        rows, _, _ = run_diagnostics(self.agent, self.options, episodes=2, seed=300_000)
        for row in rows:
            parts = sum(row[k] for k in ('reward_step', 'reward_invalid', 'reward_lines', 'reward_lock', 'reward_new_holes', 'reward_terminal'))
            self.assertAlmostEqual(row['total_reward'], parts, places=5)
        self.assertEqual(diagnostic_metrics(rows[:2])['episodes'], 2)


if __name__ == '__main__':
    unittest.main()
