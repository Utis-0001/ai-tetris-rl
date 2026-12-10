"""R4 changes only the true terminal reward and artifact identity."""
import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from rl.env import TetrisEnv, RewardConfig, reward_for_saved_run, REWARD_VERSION
from rl.diagnostics import EpisodeTracker
from rl.q_learning import QLearningAgent
from rl.run_q_learning import _episode_summary

class TerminalTests(unittest.TestCase):
    def test_terminal_only_and_telescoping(self):
        for gamma in (.995,.999):
            for cap in (1,500):
                a=TetrisEnv(seed=17,gamma=gamma,max_steps=cap)
                b=TetrisEnv(seed=17,gamma=gamma,max_steps=cap,rewards=replace(RewardConfig(),game_over_penalty=0.))
                tracker=EpisodeTracker('q_learning',a.rewards)
                total=0.
                while True:
                    obs,r,t,tr,info=a.step('drop')
                    o0,r0,t0,tr0,i0=b.step('drop')
                    self.assertEqual((obs,t,tr),(o0,t0,tr0))
                    self.assertAlmostEqual(r-r0,-6 if t else 0)
                    self.assertEqual(info['reward_terminal'],-6 if t else 0)
                    tracker.observe('drop',reward=r,info=info,obs_after=obs,terminated=t)
                    total+=r
                    if t or tr: break
                self.assertEqual(t,cap==500)
                expected=-6*gamma**(a.steps-1) if t else 0.
                self.assertAlmostEqual(a.discounted_reward-b.discounted_reward,expected)
                self.assertAlmostEqual(a.discounted_terminal,expected)
                self.assertAlmostEqual(a.discounted_reward-a.discounted_task_reward,-3.8+gamma**a.steps*info['potential_after'])
                train=_episode_summary(episode=1,seed=17,env=a,reward=total,terminated=t,truncated=tr)
                row=tracker.row(1,17,a.game.score,a.game.lines,a.game.pieces,t,tr)
                for k in ('reward_terminal','discounted_terminal','discounted_task_reward','discounted_reward'):
                    self.assertEqual(train[k],row[k])
                a.reset(17); self.assertEqual((a.terminal_total,a.discounted_terminal),(0.,0.))

    def test_old_r3_model_rejected(self):
        with self.assertRaisesRegex(ValueError,'R4 required'):
            reward_for_saved_run({'runtime':{'reward_version':'potential-line-clear-efficiency-v5'}})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'old.json'; payload=QLearningAgent().model_payload(training_config={'policy_variant':'Q'})
            payload['schema']='ai-tetris-tabular-q-v3-r3'; p.write_text(json.dumps(payload))
            with self.assertRaises(ValueError): QLearningAgent.load(p)
        self.assertEqual(reward_for_saved_run({'runtime':{'reward_version':REWARD_VERSION}}).game_over_penalty,-6)
