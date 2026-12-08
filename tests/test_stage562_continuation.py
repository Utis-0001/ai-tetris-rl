"""Stage 5.6.2: heatmap state-slice and safe model warm-start regression."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rl.env import ACTIONS
from rl.qtable_inspector import ACTION_GROUPS, heatmap_color, state_slices
from rl.training_lab_core import LabSettings
from rl import training_lab_worker as worker
from rl.continued_training import load_parent
from rl.q_learning import QLearningAgent
from rl.lab_archives import read_verified_archive


class MatrixTests(unittest.TestCase):
    def test_matrix_holds_other_eight_state_fields_fixed_and_preserves_missing(self):
        left = (2, 0, 2, 1, 1, 1, 0, 0, 0)
        right = (2, 4, 2, 1, 1, 1, 0, 0, 0)
        diff = (2, 2, 3, 1, 1, 1, 0, 0, 0)
        rows = [(left, (0., 1., 0., -1., 0., 0., 0., 0.)),
                (right, (0., 3., 0., 0., 0., 0., 0., 0.)),
                (diff, (-4., 0., 0., 0., 0., 0., 0., 0.))]
        copy = list(rows)
        slices = state_slices(rows, piece=2, sort='state', nonzero_only=False)
        self.assertEqual(len(slices), 2)
        self.assertEqual(set(slices[0][1]), {0,4})
        self.assertNotIn(2, slices[0][1])  # NOT an unseen zero value
        self.assertEqual(slices[0][1][0][1][ACTIONS.index('left')], 1.)
        self.assertEqual(rows, copy)
        self.assertEqual(len(state_slices(rows, piece=2, sort='magnitude', nonzero_only=True)),2)
        self.assertEqual(len(ACTION_GROUPS),3)

    def test_diverging_heatmap_and_zero_color(self):
        neutral = heatmap_color(0.)
        pos = heatmap_color(2., scale=2.)
        neg = heatmap_color(-2., scale=2.)
        self.assertGreater(pos[1], pos[0]); self.assertGreater(neg[0], neg[1])
        self.assertNotEqual(neutral,pos)
        with self.assertRaises(ValueError):
            heatmap_color(float('nan'))


class ContinuedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patch = patch.object(worker, 'OUTPUT_ROOT', self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def _q(self, model='Test Q'):
        with patch.object(worker, 'emit'):
            first = worker.run(LabSettings(model_name=model, episodes=2, eval_episodes=1,
                                           visualize=False, seed=42, eval_seed=400_000),
                               'lab_parent_q')
        return first

    def test_q_model_is_actually_extended_and_parent_preserved(self):
        source = self._q()
        original = source/'model_B0.json'
        before = hashlib.sha256(original.read_bytes()).digest()
        parent, _ = QLearningAgent.load(original)
        settings = LabSettings(model_name='Test Q', episodes=3, eval_episodes=1,
                               visualize=False, seed=44, eval_seed=400_000,
                               epsilon_start=0.05, epsilon_end=0.05,
                               parent_run_id=source.name,parent_variant='B0')
        with patch.object(worker, 'emit'):
            next_run = worker.run(settings,'lab_child_q')
        child, _ = QLearningAgent.load(next_run/'model_B0.json')
        info=json.loads((next_run/'summary.json').read_text())
        self.assertEqual(info['continuation']['prior_episodes'],2)
        self.assertEqual(info['continuation']['added_episodes'],3)
        self.assertEqual(info['continuation']['total_episodes'],5)
        self.assertEqual(info['continuation']['parent_model_sha256'], hashlib.sha256(original.read_bytes()).hexdigest())
        self.assertGreater(child.updates,parent.updates)
        self.assertEqual(hashlib.sha256(original.read_bytes()).digest(),before)
        with (next_run/'train_episodes_B0.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(x['episode']) for x in rows],[3,4,5])
        payload, summary = read_verified_archive(next_run/f'{next_run.name}.zip')
        self.assertEqual(summary['continuation']['total_episodes'],5)
        self.assertIn('model_B0.json',payload)

    def test_parent_integrity_and_wrong_algorithm_refused(self):
        folder = self._q()
        before = (folder/'model_B0.json').read_bytes()
        with self.assertRaises(ValueError):
            load_parent('../escape', 'B0', 'q_learning', 'Test Q', root=self.root)
        with self.assertRaises(ValueError):
            load_parent(folder.name,'DQN','dqn','Test Q',root=self.root)
        (folder/'model_B0.json').write_bytes(before+b' ')
        with self.assertRaisesRegex(ValueError,'checksum'):
            load_parent(folder.name,'B0','q_learning','Test Q',root=self.root)

    def test_warmstart_selection_validation(self):
        for args in ({'parent_run_id':'lab_a'},
                     {'parent_run_id':'../../etc','parent_variant':'B0'},
                     {'algorithm':'dqn','parent_run_id':'lab_a','parent_variant':'B0'},
                     {'policy':'ALL','parent_run_id':'lab_a','parent_variant':'B1'}):
            with self.subTest(args=args),self.assertRaises(ValueError):
                LabSettings(**args)

    def test_dqn_weights_warmstart_and_zip(self):
        from rl import dqn_lab
        class Frame:
            def __init__(self,*args,**kwargs): pass
            def show(self,*args,**kwargs): return True
        from rl.training_lab_core import LabSettings
        settings=LabSettings(algorithm='dqn',model_name='D Test',episodes=2,
                             eval_episodes=1, seed=123,eval_seed=400_000,visualize=False,
                             dqn_batch_size=4,dqn_warmup=4,dqn_buffer_size=128,
                             dqn_target_update=2,dqn_train_frequency=2)
        with patch.object(worker, 'emit'):
            first = dqn_lab.run_dqn(settings,'lab_parent_d',root=self.root,
                                    emit=lambda *a,**b: None, frame_stream_class=Frame)
        original = (first/'model_DQN.pt').read_bytes()
        old_sha = hashlib.sha256(original).hexdigest()
        parent = load_parent(first.name,'DQN','dqn','D Test',root=self.root)
        more=LabSettings(algorithm='dqn',model_name='D Test',episodes=2,
                         eval_episodes=1,seed=125,eval_seed=400_000,visualize=False,
                         parent_run_id=first.name,parent_variant='DQN',
                         dqn_batch_size=4,dqn_warmup=4,dqn_buffer_size=128,
                         dqn_target_update=2,dqn_train_frequency=2)
        second = dqn_lab.run_dqn(more,'lab_child_d',root=self.root,
                                 emit=lambda *a,**b: None, frame_stream_class=Frame,
                                 parent=parent)
        info = json.loads((second/'summary.json').read_text())
        self.assertEqual(info['continuation']['total_episodes'],4)
        self.assertEqual(hashlib.sha256((first/'model_DQN.pt').read_bytes()).hexdigest(),old_sha)
        self.assertEqual(info['warm_start'], 'weights only; fresh optimizer, replay buffer and RNG')
        _, summary = read_verified_archive(second/f'{second.name}.zip')
        self.assertEqual(summary['continuation']['total_episodes'],4)


if __name__=='__main__':
    unittest.main()
