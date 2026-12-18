"""DQN encoder, learning and exchange tests; PyTorch can be absent for Q-Learning."""
from __future__ import annotations
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from rl.training_lab_core import LabSettings
from rl.dqn_config import DQNOptions
from rl.env import TetrisEnv
from rl.dqn import OBS_SIZE, vectorize

try:
    import torch
except ImportError:
    torch=None


class DQNConfigTests(unittest.TestCase):
    def test_dqn_parameters_accept_valid_and_reject_invalid(self):
        config=LabSettings(algorithm='dqn',model_name='D01',episodes=3,eval_episodes=2,
                           dqn_device='cpu',dqn_lr=0.0005,dqn_hidden_size=64)
        opts=config.dqn_options()
        self.assertEqual(opts.dqn_lr,0.0005)
        self.assertEqual(opts.dqn_hidden_size,64)
        for kwargs in ({'dqn_batch_size':513},{'dqn_hidden_size':40},
                       {'dqn_warmup':100001},{'dqn_buffer_size':127},
                       {'dqn_batch_size':512,'dqn_buffer_size':128},
                       {'dqn_device':'gpu'}, {'dqn_lr':float('nan')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LabSettings(algorithm='dqn',**kwargs)

    def test_encoder_is_stable_and_does_not_mutate_observation(self):
        env=TetrisEnv(seed=42)
        obs,_=env.reset(seed=42)
        original=list(map(list,obs['board']))
        x=vectorize(obs)
        self.assertEqual(len(x),OBS_SIZE)
        self.assertEqual(OBS_SIZE,453)
        self.assertTrue(all(isinstance(v,float) for v in x))
        self.assertEqual(obs['board'],original)
        self.assertEqual(x,vectorize(obs))
        self.assertEqual(sum(x[:200]),0.)
        with self.assertRaises(ValueError):
            vectorize({**obs,'board':[[None]]})


@unittest.skipUnless(torch is not None,'PyTorch is an optional DQN dependency')
class DQNTrainingTests(unittest.TestCase):
    def test_replay_training_and_weights_roundtrip(self):
        from rl.dqn import DQNAgent
        agent=DQNAgent(hidden_size=64,lr=0.001,seed=5,batch_size=4,warmup=4,
                       buffer_size=128,train_frequency=1,target_update=2,device='cpu')
        env=TetrisEnv(seed=42)
        obs,_=env.reset(seed=42)
        for _ in range(6):
            act=agent.action(obs,epsilon=1.)
            nxt,reward,term,trunc,_=env.step(act)
            agent.remember(obs,act,reward,nxt,term,trunc)
            loss=agent.learn()
            if term or trunc:
                nxt,_=env.reset(seed=52)
            obs=nxt
        self.assertGreater(agent.updates,0)
        self.assertIsInstance(loss,float)
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'model.pt'
            state=agent.action(obs,epsilon=0.,rng=__import__('random').Random(1))
            agent.save(file)
            loaded=DQNAgent.load(file,hidden_size=64,device='cpu')
            again=loaded.action(obs,epsilon=0.,rng=__import__('random').Random(1))
            self.assertEqual(state,again)
            with self.assertRaises(FileExistsError):
                agent.save(file)

    def test_reject_corrupt_weight_values_and_dtypes(self):
        from rl.dqn import DQNAgent
        agent = DQNAgent(hidden_size=64, seed=7, device='cpu')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = agent.online.state_dict()
            target_name = next(iter(original))

            values = {name: value.clone() for name, value in original.items()}
            values[target_name].flatten()[0] = float('nan')
            bad_nan = root / 'bad_nan.pt'
            from rl.env import REWARD_VERSION
            torch.save({'reward_version': REWARD_VERSION, 'gamma': agent.gamma, 'weights': values}, bad_nan)
            with self.assertRaisesRegex(ValueError, 'non-finite'):
                DQNAgent.load(bad_nan, hidden_size=64, device='cpu')

            values = {name: value.clone() for name, value in original.items()}
            values[target_name] = values[target_name].to(torch.float64)
            bad_type = root / 'bad_type.pt'
            from rl.env import REWARD_VERSION
            torch.save({'reward_version': REWARD_VERSION, 'gamma': agent.gamma, 'weights': values}, bad_type)
            with self.assertRaisesRegex(ValueError, 'dtype'):
                DQNAgent.load(bad_type, hidden_size=64, device='cpu')

    def test_dqn_lab_smoke_and_verified_zip_import_export(self):
        from rl.dqn_lab import run_dqn
        from rl.lab_archives import read_verified_archive, import_lab_zip, export_lab_zip
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'results'
            export=Path(temp)/'exports'
            root.mkdir()
            settings=LabSettings(algorithm='dqn',model_name='teammate-D01',episodes=2,
                                 eval_episodes=2,max_steps=3000,visualize=False,dqn_device='cpu',
                                 dqn_hidden_size=64,dqn_batch_size=4,dqn_warmup=4,
                                 dqn_train_frequency=2,dqn_buffer_size=128)
            events=[]
            run=run_dqn(settings,'lab_dqn_001',root=root,emit=lambda name,**kw:events.append((name,kw)),
                        frame_stream_class=None)
            summary=json.loads((run/'summary.json').read_text())
            self.assertEqual(summary['algorithm'],'deep_q_network')
            self.assertEqual(summary['variants'],['DQN'])
            self.assertGreater(summary['gradient_updates'],0)
            self.assertTrue((run/'model_DQN.pt').is_file())
            packed,read_summary=read_verified_archive(run/'lab_dqn_001.zip')
            self.assertIn('model_DQN.pt',packed)
            self.assertEqual(read_summary['encoder'],summary['encoder'])
            self.assertTrue(any(e=='done' for e,_ in events))
            imported=import_lab_zip(run/'lab_dqn_001.zip',root=root)
            self.assertTrue((imported/'model_DQN.pt').is_file())
            self.assertEqual((imported/'model_DQN.pt').read_bytes(),(run/'model_DQN.pt').read_bytes())
            exported=export_lab_zip(imported,root=root,export_root=export)
            self.assertEqual(exported.read_bytes(),(run/'lab_dqn_001.zip').read_bytes())
            from rl.training_lab_core import completed_lab_runs
            found=completed_lab_runs(root)
            self.assertEqual({v['algorithm'] for v in found},{'dqn'})


if __name__=='__main__': unittest.main()
