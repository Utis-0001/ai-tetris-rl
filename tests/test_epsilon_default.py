import unittest
from dataclasses import asdict

from rl.dqn_config import DQNOptions, dqn_options_from_saved
from rl.run_q_learning import TrainingOptions
from rl.training_lab_core import LabSettings
from rl.limits import default_epsilon_decay_episodes


class EpsilonDefaultTests(unittest.TestCase):
    def test_budget_proportional_defaults(self):
        for n, expected in ((1, 1), (3, 3), (100, 70), (200, 140), (1000, 700),
                            (5000, 3500), (10000, 7000), (25000, 17500),
                            (50000, 35000), (1000000, 700000), (10000000, 7000000)):
            for cls in (TrainingOptions, DQNOptions, LabSettings):
                with self.subTest(n=n, cls=cls):
                    cfg = cls(episodes=n, eval_seed=20000000)
                    self.assertEqual(cfg.epsilon_decay_episodes, expected)
                    self.assertEqual(asdict(cfg)['epsilon_decay_episodes'], expected)
                    if cls is not LabSettings:
                        self.assertAlmostEqual(cfg.epsilon_at(expected), .05)
                        self.assertAlmostEqual(cfg.epsilon_at(0), 1.)

    def test_gui_auto_manual_and_clear_both_algorithms(self):
        for algorithm in ('q_learning', 'dqn'):
            values = asdict(LabSettings(algorithm=algorithm))
            values['episodes'] = '50000'
            for raw, expected in (('',35000), ('150',150), ('',35000)):
                values['epsilon_decay_episodes'] = raw
                cfg = LabSettings.from_gui(values, policy='Q', visualize=False, algorithm=algorithm)
                self.assertEqual(cfg.epsilon_decay_episodes, expected)
                opts = cfg.training_options() if algorithm == 'q_learning' else cfg.dqn_options()
                self.assertEqual(opts.epsilon_decay_episodes, expected)
            for raw in ('0', '-1', '1.5', 'bad'):
                values['epsilon_decay_episodes'] = raw
                with self.assertRaises(ValueError):
                    LabSettings.from_gui(values, policy='Q', visualize=False, algorithm=algorithm)

    def test_explicit_saved_values_preserved(self):
        q = TrainingOptions(episodes=10000, epsilon_decay_episodes=150)
        d = DQNOptions(episodes=10000, epsilon_decay_episodes=150)
        self.assertEqual(TrainingOptions(**asdict(q)).epsilon_decay_episodes, 150)
        self.assertEqual(dqn_options_from_saved(asdict(d)).epsilon_decay_episodes, 150)
        self.assertEqual(LabSettings(episodes=10000, epsilon_decay_episodes=150).epsilon_decay_episodes, 150)
        for bad in (0, -1, True, 1.5, 10000001):
            with self.assertRaises(ValueError):
                default_epsilon_decay_episodes(bad)
