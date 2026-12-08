"""Stage 5.6 regression: analytics must not modify source model or logs."""
import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from rl.env import ACTIONS
from rl.q_learning import QLearningAgent
from rl.lab_analytics import load_actions, load_curve, load_qtable, export_qtable_csv


class AnalyticsDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root / 'lab_analytics_test'
        self.folder.mkdir()
        agent = QLearningAgent(seed=42)
        from rl.state_encoder import encode_state
        from rl.env import TetrisEnv
        env = TetrisEnv()
        obs, _ = env.reset(seed=42)
        state = encode_state(obs, version=agent.encoder_version)
        agent.update(state, 'drop', 2.0, state, terminated=True)
        agent.save(self.folder/'model_B0.json', training_config={'episodes':2})
        self._csv('train_episodes_B0.csv',
                  ['episode','total_reward','score','lines','steps','epsilon','unique_states','q_updates'],
                  [[1,2,10,0,2,1,1,1],[2,4,30,1,4,0.5,1,2]])
        self._csv('evaluation_episodes.csv',
                  ['variant','episode','total_reward','score','lines','steps'],
                  [['B0',1,5,10,1,3],['B1',1,100,200,9,300],['B0',2,-1,20,0,4]])
        self._csv('action_counts.csv',
                  ['variant','action','count','invalid_count'],
                  [['B0', a, i+1, 0] for i,a in enumerate(ACTIONS)])

    def _csv(self, name, fields, rows):
        with (self.folder/name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)

    def _digest(self):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.folder.iterdir()}

    def test_chart_train_and_evaluation_and_readonly(self):
        before = self._digest()
        train = load_curve(self.folder, 'B0', phase='train', metric='total_reward',
                           expected_episodes=2, root=self.root)
        self.assertEqual(train.points, ((1.,2.),(2.,4.)))
        self.assertEqual(train.mean, 3.)
        ev = load_curve(self.folder, 'B0', phase='eval', metric='score',
                        expected_episodes=2, root=self.root)
        self.assertEqual(ev.points, ((1.,10.),(2.,20.)))
        self.assertEqual(before, self._digest())

    def test_qtable_values_and_stats_are_readonly(self):
        before = self._digest()
        report = load_qtable(self.folder, 'B0', root=self.root)
        self.assertEqual(report.states, 1)
        self.assertEqual(report.updates, 1)
        self.assertEqual(report.statistics['positive'], 1)
        self.assertAlmostEqual(report.rows[0][1][ACTIONS.index('drop')], 0.3)
        self.assertEqual(before, self._digest())

    def test_export_qtable_is_explicit_unique_and_does_not_modify_model(self):
        before = self._digest()
        dest = self.root/'training_exports'
        one = export_qtable_csv(self.folder,'B0',destination=dest,root=self.root)
        two = export_qtable_csv(self.folder,'B0',destination=dest,root=self.root)
        self.assertNotEqual(one,two)
        with one.open(encoding='utf-8', newline='') as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),1)
        self.assertIn('q_drop', rows[0])
        self.assertEqual(before,self._digest())

    def test_dqn_has_no_tabular_qtable(self):
        with self.assertRaisesRegex(ValueError, 'no Q-Table'):
            load_qtable(self.folder, 'DQN', root=self.root)

    def test_actions_are_evaluation_only(self):
        counts = load_actions(self.folder, 'B0', root=self.root)
        self.assertEqual(len(counts), len(ACTIONS))
        self.assertEqual(counts[0]['count'], 1)
        self.assertAlmostEqual(sum(row['percentage'] for row in counts), 100.)

    def test_invalid_or_external_files_refused(self):
        with self.assertRaises(ValueError):
            load_curve(self.root, 'B0', phase='train',metric='score',
                       expected_episodes=2,root=self.root)
        with self.assertRaises(ValueError):
            load_curve(self.folder, 'B0', phase='train',metric='unknown',
                       expected_episodes=2,root=self.root)
        self._csv('train_episodes_B0.csv', ['episode','score'], [[1,'nan']])
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            load_curve(self.folder, 'B0', phase='train',metric='score',
                       expected_episodes=2,root=self.root)

    def test_downsampling_bounds_plot_points(self):
        self._csv('train_episodes_B0.csv', ['episode','total_reward'],
                  [[i,i] for i in range(1,1001)])
        curve=load_curve(self.folder,'B0',phase='train',metric='total_reward',
                         expected_episodes=1000,root=self.root)
        self.assertLessEqual(len(curve.points), 320)
        self.assertEqual(curve.episodes,1000)
        self.assertAlmostEqual(curve.mean,500.5)

    def test_missing_file_does_not_create_anything(self):
        before=self._digest()
        with self.assertRaises(ValueError):
            load_curve(self.folder,'B2',phase='train',metric='score',
                       expected_episodes=2,root=self.root)
        self.assertEqual(before,self._digest())

    def test_analytics_gui_contract(self):
        source=(Path(__file__).resolve().parents[1]/'training_lab_views.py').read_text()
        ui=(Path(__file__).resolve().parents[1]/'training_lab_ui.py').read_text()
        self.assertIn("self._button('Analytics'",source)
        self.assertIn("elif self.status == 'analytics':",source)
        self.assertIn('self.open_analytics',source)
        self.assertIn('self._draw_live_reward()',source)
        self.assertIn('class TrainingLabUI(TrainingAnalyticsViews, TrainingLabViews):',ui)

if __name__ == '__main__':
    unittest.main()
