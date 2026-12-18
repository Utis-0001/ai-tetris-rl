"""R2 checks, including invariance and compatibility at the actual env boundary."""
import csv
import hashlib
import importlib.util
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from board import Board
from game import Game
from rl.env import REWARD_VERSION, RewardConfig, TetrisEnv, reward_for_saved_run
from rl.q_learning import QLearningAgent
from rl.limits import MAX_TRAIN_EPISODES
from rl.training_lab_core import LabSettings
from rl.lab_archives import read_verified_archive, import_lab_zip
from single_ai import SingleAI, current_models

class RewardTests(unittest.TestCase):
    def test_board_quality_and_accessible_near_row(self):
        r = RewardConfig()
        good, bad, worse = Board(), Board(), Board()
        good.grid[-1][:4] = ['I'] * 4
        bad.grid[-2][:4] = ['I'] * 4
        worse.grid[-4][:4] = ['I'] * 4
        self.assertGreater(r.potential(good), r.potential(bad))
        self.assertGreater(r.potential(bad), r.potential(worse))
        near, blocked = Board(), Board()
        near.grid[-1][:9] = ['I'] * 9
        blocked.grid[-1][:9] = ['I'] * 9
        blocked.grid[-2][9] = 'I'
        self.assertGreater(r.potential(near), r.potential(blocked))
        self.assertTrue(0 <= r.potential(worse) <= 4.4)

    def test_stationary_actions_negative_and_no_positive_cycle(self):
        for gamma in (.95, .98, .995, 1.):
            env = TetrisEnv(seed=4, gamma=gamma)
            env.game.kind='T'
            for a in ('cw','ccw','left','right','noop'):
                _, r, term, trunc, info = env.step(a)
                self.assertFalse(term or trunc)
                self.assertEqual(info['pieces_locked'],0)
                self.assertAlmostEqual(info['potential_before'],info['potential_after'])
                self.assertLess(r,0)

    def test_telescoping_terminal_and_truncation(self):
        for gamma in (.95,.98,.995,1.):
            for budget in (2,500):
                env=TetrisEnv(seed=17,gamma=gamma,max_steps=budget)
                initial=env.rewards.potential(env.game.board)
                for _ in range(budget):
                    _, r, term, trunc, info=env.step('drop')
                    if term or trunc: break
                self.assertTrue(term or trunc)
                self.assertEqual(info['potential_after']==0,term)
                expect=-initial+gamma**env.steps*info['potential_after']
                self.assertAlmostEqual(env.discounted_reward-env.discounted_task_reward,expect,places=9)

    def test_line_reward_and_no_bonus_for_lock(self):
        env=TetrisEnv(seed=2,gamma=.995)
        env.step('drop')
        self.assertAlmostEqual(env.discounted_task_reward,-.002)
        env.reset(seed=2)
        g=env.game; g.kind='I'; g.rotation=0; g.x=0; g.y=0
        g.board.grid[-1]=[None]*4+['J']*6
        _, r, term, trunc, i=env.step('drop')
        self.assertEqual(i['lines_cleared'],1)
        self.assertAlmostEqual(r-i['reward_shaping'],9.998)

    def test_old_reward_and_raw_model_rejected(self):
        with self.assertRaises(ValueError):
            reward_for_saved_run({'runtime':{'reward_version':'bounded-placement-quality-v3'}})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'old.json'
            v=QLearningAgent().model_payload(training_config={'policy_variant':'Q'})
            v['schema']='ai-tetris-tabular-q-v1'; p.write_text(json.dumps(v))
            with self.assertRaises(ValueError): QLearningAgent.load(p)

    def test_training_budget_preserved(self):
        for algorithm in ("q_learning", "dqn"):
            LabSettings(algorithm=algorithm, model_name="Budget", episodes=MAX_TRAIN_EPISODES, eval_seed=20_000_000)
            with self.assertRaises(ValueError):
                LabSettings(algorithm=algorithm, model_name="Budget", episodes=MAX_TRAIN_EPISODES + 1, eval_seed=20_000_000)

    def test_q_export_discount_consistency_and_inference(self):
        self._smoke('q_learning')

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'),'DQN unavailable')
    def test_dqn_export_discount_consistency_and_inference(self):
        self._smoke('dqn')

    def _smoke(self,algorithm):
        from rl import training_lab_worker as worker
        from rl.continued_training import load_parent
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            settings=LabSettings(algorithm=algorithm,model_name='Smoke R2',episodes=2,eval_episodes=2,
                max_steps=3000,visualize=False,gamma=.995,dqn_device='cpu',dqn_hidden_size=64,dqn_batch_size=4,
                dqn_buffer_size=128,dqn_warmup=4,dqn_target_update=8)
            run='lab_stage59_test'
            with patch.object(worker,'OUTPUT_ROOT',root): folder=worker.run(settings,run)
            archive=folder/(run+'.zip')
            _,summary=read_verified_archive(archive)
            self.assertEqual(summary['runtime']['reward_version'], REWARD_VERSION)
            self.assertEqual(summary['runtime']['reward_gamma'],.995)
            model=current_models(root)[0]; before=hashlib.sha256(model[2].read_bytes()).digest()
            ai=SingleAI(*model); self.assertEqual(ai.agent.gamma,.995)
            game=Game(seed=11)
            for _ in range(3000):
                if game.game_over: break
                a=ai.action(game); self.assertIn(a,game.legal_actions()); game.act(a); game.update(.1)
            self.assertEqual(hashlib.sha256(model[2].read_bytes()).digest(),before)
            with (folder/'evaluation_episodes.csv').open() as f:
                for row in csv.DictReader(f):
                    self.assertAlmostEqual(float(row['discounted_reward']),float(row['discounted_task_reward'])+float(row['discounted_shaping']),places=5)
                    if row['terminated']=='True': self.assertAlmostEqual(float(row['discounted_shaping']),-3.8,places=5)
            imported=import_lab_zip(archive,root=root)
            variant='DQN' if algorithm=='dqn' else 'Q'
            parent=load_parent(imported.name,variant,algorithm,'Smoke R2',root=root)
            self.assertEqual(parent.prior_episodes,2)
            from dataclasses import replace
            parent_digest=hashlib.sha256(parent.model_file.read_bytes()).digest()
            next_settings=replace(settings,episodes=1,eval_episodes=1,seed=101,eval_seed=401000,
                                  parent_run_id=imported.name,parent_variant=variant,gamma=.98)
            with patch.object(worker,'OUTPUT_ROOT',root):
                next_folder=worker.run(next_settings,'lab_stage59_continue')
            _, next_summary=read_verified_archive(next_folder/'lab_stage59_continue.zip')
            self.assertEqual(next_summary['runtime']['reward_gamma'],.98)
            self.assertEqual(next_summary['continuation']['total_episodes'],3)
            self.assertEqual(hashlib.sha256(parent.model_file.read_bytes()).digest(),parent_digest)

            if algorithm=='dqn':
                from rl.dqn import DQNAgent
                p=root/'raw_old.pt'; ai.agent.torch.save(ai.agent.online.state_dict(),p)
                with self.assertRaisesRegex(ValueError,'R4 required'): DQNAgent.load(p,hidden_size=64)
