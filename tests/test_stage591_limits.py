"""Long-run capacity regression tests; no million-episode training required."""
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rl import q_learning, lab_analytics, lab_archives
from rl.limits import (MAX_TRAIN_EPISODES, MAX_Q_STATES, MAX_Q_MODEL_BYTES,
                       MAX_TRAIN_CSV_BYTES, MAX_ARCHIVE_BYTES, MAX_TOTAL_UNPACKED)
from rl.env import ACTIONS
from rl.state_encoder import STATE_LIMITS
from rl.training_lab_core import LabSettings
from rl.dqn_config import DQNOptions
from rl.run_q_learning import TrainingOptions


class CapacityTests(unittest.TestCase):
    def test_consistent_limits_and_seed_validation(self):
        self.assertEqual(MAX_TRAIN_EPISODES, 10_000_000)
        self.assertEqual(MAX_Q_STATES, 1_000_000)
        self.assertEqual(q_learning.MAX_STATES, MAX_Q_STATES)
        self.assertEqual(q_learning.MAX_MODEL_BYTES, MAX_Q_MODEL_BYTES)
        self.assertEqual(lab_analytics.MAX_ROWS, MAX_TRAIN_EPISODES)
        self.assertEqual(lab_analytics.MAX_CSV_BYTES, MAX_TRAIN_CSV_BYTES)
        self.assertEqual(lab_archives.MAX_CSV_BYTES, MAX_TRAIN_CSV_BYTES)
        self.assertEqual(lab_archives.MAX_ARCHIVE_BYTES, MAX_ARCHIVE_BYTES)
        self.assertGreaterEqual(MAX_TOTAL_UNPACKED, MAX_Q_MODEL_BYTES + MAX_TRAIN_CSV_BYTES)
        for algorithm in ('q_learning', 'dqn'):
            settings = LabSettings(algorithm=algorithm, episodes=MAX_TRAIN_EPISODES, eval_seed=20_000_000)
            options = settings.training_options() if algorithm == 'q_learning' else settings.dqn_options()
            self.assertEqual(options.episodes, MAX_TRAIN_EPISODES)
            with self.assertRaises(ValueError):
                LabSettings(algorithm=algorithm, episodes=MAX_TRAIN_EPISODES, eval_seed=400_000)
            for bad in (MAX_TRAIN_EPISODES + 1, True, 0):
                with self.assertRaises(ValueError):
                    LabSettings(algorithm=algorithm, episodes=bad, eval_seed=20_000_000)
        for cls in (TrainingOptions, DQNOptions):
            self.assertEqual(cls(episodes=MAX_TRAIN_EPISODES, eval_seed=20_000_000).episodes, MAX_TRAIN_EPISODES)
            with self.assertRaises(ValueError):
                cls(episodes=MAX_TRAIN_EPISODES+1, eval_seed=20_000_000)

    def test_large_q_roundtrip_exceeds_previous_state_limit(self):
        agent = q_learning.QLearningAgent()
        states = itertools.islice(itertools.product(*(range(n) for n in STATE_LIMITS)), 100_001)
        for state in states:
            agent.q_table[state] = [-0.1234567890123456] * len(ACTIONS)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root/'lab_capacity'
            folder.mkdir()
            path = folder/'model_Q.json'
            config = {'policy_variant':'Q'}
            agent.save(path, training_config=config)
            loaded, metadata = q_learning.QLearningAgent.load(path)
            self.assertEqual(len(loaded.q_table), 100_001)
            self.assertEqual(loaded.q_table, agent.q_table)
            self.assertEqual(metadata, config)
            report = lab_analytics.load_qtable(folder, 'Q', root=root)
            self.assertEqual(report.states, 100_001)
            self.assertEqual(report.statistics['values'], 100_001 * len(ACTIONS))
            with self.assertRaises(FileExistsError):
                agent.save(path, training_config=config)

    def test_capacity_still_enforced_without_discarding_states(self):
        agent = q_learning.QLearningAgent()
        state1, state2 = itertools.islice(itertools.product(*(range(n) for n in STATE_LIMITS)), 2)
        with patch.object(q_learning, 'MAX_STATES', 1):
            agent.update(state1, ACTIONS[0], 1., state2, terminated=True)
            with self.assertRaises(MemoryError):
                agent.update(state2, ACTIONS[0], 1., state1, terminated=True)
            self.assertEqual(set(agent.q_table), {state1})
            agent.update(state1, ACTIONS[0], 1., state2, terminated=True)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'model.json'
            with patch.object(q_learning, 'MAX_MODEL_BYTES', 10):
                with self.assertRaises(ValueError):
                    agent.save(path, training_config={'policy_variant':'Q'})
                self.assertFalse(path.exists())
            agent.save(path, training_config={'policy_variant':'Q'})
            self.assertEqual(json.loads(path.read_text()), agent.model_payload(training_config={'policy_variant':'Q'}))

    def test_learning_curve_accepts_more_than_old_row_and_size_limits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root/'lab_capacity'
            folder.mkdir()
            path = folder/'train_episodes_Q.csv'
            # More than old 300k rows and 16 MiB cap; valid metric values.
            with path.open('w', encoding='utf-8') as stream:
                stream.write('episode,total_reward,comment\n')
                for i in range(1, 320_001):
                    stream.write(f'{i},-3.8,{"x"*50}\n')
            self.assertGreater(path.stat().st_size, 16*1024*1024)
            curve = lab_analytics.load_curve(folder, 'Q', phase='train', metric='total_reward', expected_episodes=320_000, root=root)
            self.assertEqual(curve.episodes, 320_000)
            self.assertAlmostEqual(curve.mean, -3.8)
            self.assertLessEqual(len(curve.points), lab_analytics.MAX_POINTS)
