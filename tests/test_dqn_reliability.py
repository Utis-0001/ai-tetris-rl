"""DQN compact replay and no-resume policy regression tests."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rl.training_lab_core import LabSettings
from rl.dqn_config import DQNOptions, dqn_options_from_saved

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None


@unittest.skipUnless(np is not None and torch is not None,
                     'DQN optional dependencies unavailable')
class DQNReliabilityTests(unittest.TestCase):
    def test_float32_replay_memory_and_safe_arrays(self):
        from rl.dqn import DQNAgent, OBS_SIZE
        from rl.env import TetrisEnv
        agent = DQNAgent(hidden_size=64,seed=14,buffer_size=128,batch_size=4,warmup=4,device='cpu')
        obs, _ = TetrisEnv(seed=99).reset(seed=99)
        for _ in range(5):
            agent.remember(obs,'noop',0.0,obs,False,False)
        item=agent.replay.sample(agent.rng,1)[0]
        self.assertEqual(item[0].dtype, np.float32)
        self.assertEqual(item[0].shape, (OBS_SIZE,))
        self.assertLessEqual(item[0].nbytes, OBS_SIZE*4)
        raw = agent.replay.export_arrays()
        self.assertEqual(raw['states'].shape,(5,OBS_SIZE))
        clone = DQNAgent(hidden_size=64,seed=14,buffer_size=128,batch_size=4,warmup=4,device='cpu')
        clone.replay.import_arrays(raw)
        self.assertEqual(len(clone.replay),5)
        np.testing.assert_array_equal(clone.replay.export_arrays()['states'],raw['states'])
        raw['states'][0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'values'):
            clone.replay.import_arrays(raw)

    def test_no_resume_and_complete_model_export(self):
        from rl.dqn_lab import run_dqn
        settings=LabSettings(algorithm='dqn',model_name='No Resume',episodes=2,
                             eval_episodes=1,max_steps=3000,visualize=False,dqn_device='cpu',
                             dqn_hidden_size=64,dqn_batch_size=4,dqn_warmup=4,
                             dqn_buffer_size=128,dqn_train_frequency=2)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            completed=run_dqn(settings,'lab_complete',root=root,
                              emit=lambda *args, **kwargs: None,frame_stream_class=None)
            self.assertTrue((completed/'model_DQN.pt').is_file())
            self.assertTrue((completed/'lab_complete.zip').is_file())
            self.assertFalse((completed/'.checkpoints').exists())
            self.assertFalse((root/'.pending_lab_complete').exists())
            from zipfile import ZipFile
            with ZipFile(completed/'lab_complete.zip') as z:
                self.assertTrue(all('checkpoint' not in n.lower() for n in z.namelist()))
            class SimulatedStop(Exception): pass
            def interrupt(event, **data):
                if event=='progress': raise SimulatedStop()
            with self.assertRaises(SimulatedStop):
                run_dqn(settings,'lab_stopped',root=root,
                        emit=interrupt,frame_stream_class=None)
            self.assertTrue((root/'.pending_lab_stopped').is_dir())
            self.assertFalse((root/'lab_stopped').exists())
            self.assertFalse((root/'.pending_lab_stopped'/'.checkpoints').exists())

    def test_legacy_dqn_model_metadata_is_readable(self):
        from dataclasses import asdict
        original=asdict(DQNOptions())
        old={**original,'dqn_checkpoint_every':25}
        self.assertEqual(dqn_options_from_saved(old),DQNOptions())
        self.assertNotIn('dqn_checkpoint_every',asdict(LabSettings()))
        for value in (0,10001,'25',True):
            with self.subTest(value=value),self.assertRaises(ValueError):
                dqn_options_from_saved({**original,'dqn_checkpoint_every':value})
        with self.assertRaises(TypeError):
            dqn_options_from_saved({**original,'unexpected_parameter':1})

    def test_provenance_records_rewards_and_runtime_without_importing_pygame(self):
        from rl.experiment_metadata import training_provenance
        from rl.env import ACTIONS, RewardConfig
        from dataclasses import asdict
        info=training_provenance(algorithm='dqn',encoder='tetris-dqn-board-v1')
        self.assertEqual(info['action_space'],list(ACTIONS))
        self.assertEqual(info['reward_config'],asdict(RewardConfig()))
        self.assertIsInstance(info['python_version'],str)
        self.assertIn('numpy_version',info)
