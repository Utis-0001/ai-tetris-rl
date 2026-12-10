"""R3: costs and observation match across human-game and RL stepping."""
import copy
import math
import random
import unittest

from game import Game, CYCLE_ACTIONS
from rl.env import TetrisEnv, RewardConfig, reward_for_saved_run
from rl.state_encoder import encode_state
from rl.dqn import vectorize
from rl.qtable_inspector import readable_state
from rl.state_encoder import ENCODER_VERSION


class EfficiencyTests(unittest.TestCase):
    def env(self, **kw):
        e = TetrisEnv(seed=4, **kw)
        e.game.kind = 'T'
        return e

    def test_horizontal_and_rotation_cycle_only(self):
        for forward, reverse in [('left','right'), ('cw','ccw')]:
            e = self.env()
            _, _, _, _, first = e.step(forward)
            self.assertEqual(first['reward_efficiency'], 0)
            obs = e.observation()
            self.assertIn(reverse, obs['cycle_risk'])
            bit = 1 << CYCLE_ACTIONS.index(reverse)
            self.assertTrue(encode_state(obs)[-1] & bit)
            self.assertIn(reverse, readable_state(encode_state(obs), ENCODER_VERSION)['cycle_risk'])
            self.assertEqual(vectorize(obs)[-12 + CYCLE_ACTIONS.index(reverse)], 1)
            _, _, _, _, second = e.step(reverse)
            self.assertTrue(second['cycle_revisit'])
            self.assertEqual(second['reward_efficiency'], -.02)

    def test_four_turn_loop_and_down_reset(self):
        e = self.env()
        for i in range(4):
            _, _, _, _, info = e.step('cw')
            if i == 0: self.assertFalse(info['cycle_revisit'])
        self.assertTrue(info['cycle_revisit'])
        e.step('down')
        self.assertNotIn('cw', e.observation()['cycle_risk'])
        e.step('hold')
        self.assertFalse(e.observation()['cycle_risk'])
        e.step('drop')
        self.assertFalse(e.observation()['cycle_risk'])
        e.reset(5)
        self.assertEqual(e.efficiency_total, 0)
        self.assertFalse(e.observation()['cycle_risk'])

    def test_noop_only_costs_when_no_progress(self):
        e = self.env()
        _, _, _, _, info = e.step('noop')
        self.assertEqual(info['reward_efficiency'], -.004)
        e.game.gravity_elapsed = .74
        _, _, _, _, info = e.step('noop')
        self.assertFalse(info['idle_no_progress'])
        self.assertEqual(info['reward_efficiency'], 0)

    def test_mask_predicts_actual_cost_and_stays_legal(self):
        rng = random.Random(7)
        e = self.env(max_steps=3000)
        for _ in range(350):
            obs = e.observation()
            self.assertTrue(set(obs['cycle_risk']) <= set(obs['legal_actions']))
            for a in set(obs['legal_actions']) & set(CYCLE_ACTIONS):
                g = copy.deepcopy(e.game)
                g.act(a)
                self.assertEqual(g.last_cycle, a in obs['cycle_risk'])
            action = rng.choice(obs['legal_actions'])
            _, _, term, trunc, _ = e.step(action)
            if term or trunc: e.reset(rng.randrange(10000))

    def test_potential_and_efficiency_decomposition(self):
        for gamma in (.995, .999):
            e = self.env(gamma=gamma, max_steps=10)
            costs = []
            for a in ('left','right','cw','ccw','noop','noop','drop','noop','noop','drop'):
                _, _, term, trunc, i = e.step(a)
                costs.append(i['reward_efficiency'])
                if term or trunc: break
            self.assertAlmostEqual(e.efficiency_total, sum(costs))
            self.assertAlmostEqual(e.discounted_efficiency, sum(gamma**i*c for i,c in enumerate(costs)))
            expected = -3.8 + gamma**e.steps*i['potential_after']
            self.assertAlmostEqual(e.discounted_reward-e.discounted_task_reward, expected)

    def test_r2_rejected_and_bounded_costs(self):
        with self.assertRaisesRegex(ValueError,'R4 required'):
            reward_for_saved_run({'runtime': {'reward_version': 'potential-line-clear-v4'}})
        with self.assertRaises(ValueError): RewardConfig(cycle_penalty=.01)
        with self.assertRaises(ValueError): RewardConfig(idle_penalty=-1)
