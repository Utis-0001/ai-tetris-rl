"""R1, versioned encoders and legality regressions."""
import unittest
import tempfile
from pathlib import Path
from rl.env import TetrisEnv, RewardConfig, reward_for_saved_run, R0_REWARD_VERSION, ACTIONS
from rl.state_encoder import encode_state, ENCODER_VERSION, V2_ENCODER_VERSION
from rl.q_learning import QLearningAgent
from rl.diagnostics import EpisodeTracker
from rl.policy_variants import legal_actions
from rl.dqn import OBS_SIZE, LEGACY_OBS_SIZE, vectorize
from rl.dqn_config import DQN_ENCODER, LEGACY_DQN_ENCODER
try:
    import torch
except ImportError:
    torch = None

class RewardAndStateTests(unittest.TestCase):
    def test_quality_bounds_and_no_nonlock_bonus(self):
        r=RewardConfig()
        for changes,expected in [((0,1,2),.3),((3,2,4),0.),((-10,-10,-10),1.5),((0,0,0),.5)]:
            self.assertAlmostEqual(sum(r.placement_components(1,*changes)),expected)
        self.assertEqual(sum(r.placement_components(0,-5,-5,-5)),0.)
        self.assertEqual(reward_for_saved_run({'runtime':{'reward_version':R0_REWARD_VERSION}}),RewardConfig.r0())

    def test_tracker_and_actual_drop(self):
        env=TetrisEnv(seed=2); g=env.game
        g.kind,g.rotation,g.x,g.y='O',0,0,0
        obs,r,term,trunc,info=env.step('drop')
        self.assertAlmostEqual(info['reward_placement'],.2)
        self.assertAlmostEqual(r,.198)
        tracker=EpisodeTracker('DQN',env.rewards)
        tracker.observe('drop',reward=r,info=info,obs_after=obs,terminated=term)
        self.assertAlmostEqual(tracker.total_reward,r)

    def test_valley_and_timing_distinguish_old_alias(self):
        env=TetrisEnv(seed=1); g=env.game
        def grid(valley):
            g.board.grid=[[None]*10 for _ in range(20)]
            for y in range(16,20):
                for x in range(10):
                    if x not in valley: g.board.grid[y][x]='J'
            return g.observation()
        a,b=grid((4,5)),grid((2,3))
        self.assertEqual(encode_state(a,version=V2_ENCODER_VERSION),encode_state(b,version=V2_ENCODER_VERSION))
        self.assertNotEqual(encode_state(a),encode_state(b))
        self.assertNotEqual(encode_state({**a,'grounded':True,'lock_elapsed':0.1}),encode_state({**a,'grounded':True,'lock_elapsed':0.4}))
        self.assertEqual(len(encode_state(a)),12)
        self.assertEqual(len(vectorize(a)),449)
        self.assertEqual(len(vectorize(a,encoder=LEGACY_DQN_ENCODER)),436)
        self.assertNotEqual(vectorize(a),vectorize({**a,'gravity_elapsed':.2}))

    def test_mask_matches_real_game(self):
        import copy
        env=TetrisEnv(seed=3)
        for i in range(25):
            g=env.game
            if g.game_over: break
            mask=legal_actions(g)
            self.assertEqual(mask,g.observation()['legal_actions'])
            for a in ACTIONS:
                self.assertEqual(a in mask,copy.deepcopy(g).act(a) is not False)
            env.step(mask[i%len(mask)])

@unittest.skipIf(torch is None,'torch unavailable')
class DQNMaskTests(unittest.TestCase):
    def test_greedy_exploration_and_masked_bootstrap(self):
        from rl.dqn import DQNAgent
        env=TetrisEnv(seed=1); g=env.game; g.kind='O'; g.x=0; g.hold_used=True
        obs=g.observation()
        agent=DQNAgent(hidden_size=64,gamma=.5,batch_size=4,warmup=4,train_frequency=1,device='cpu')
        with torch.no_grad():
            for p in agent.online.parameters(): p.zero_()
            for p in agent.target.parameters(): p.zero_()
            agent.online[-1].bias[ACTIONS.index('hold')]=100
            agent.online[-1].bias[ACTIONS.index('drop')]=1
            agent.target[-1].bias[ACTIONS.index('hold')]=100
            agent.target[-1].bias[ACTIONS.index('drop')]=2
        self.assertEqual(agent.action(obs), 'drop')
        self.assertTrue(all(agent.action(obs,epsilon=1.) in obs['legal_actions'] for _ in range(100)))
        # Target=1, estimate=0 for noop, Huber loss=.5; invalid hold must not bootstrap.
        for _ in range(4): agent.remember(obs,'noop',0.,obs,False,True)
        self.assertAlmostEqual(agent.learn(),.5,places=5)
        # Terminal with empty mask must produce finite loss (no -inf * 0).
        agent.replay.items.clear()
        terminal={**obs,'legal_actions':(), 'game_over':True}
        for _ in range(4): agent.remember(obs,'noop',0.,terminal,True,False)
        import math
        self.assertTrue(math.isfinite(agent.learn()))

    def test_old_and_new_weights_roundtrip(self):
        from rl.dqn import DQNAgent
        with tempfile.TemporaryDirectory() as tmp:
            for encoder,size in [(LEGACY_DQN_ENCODER,LEGACY_OBS_SIZE),(DQN_ENCODER,OBS_SIZE)]:
                p=Path(tmp)/f'{size}.pt'
                agent=DQNAgent(hidden_size=64,device='cpu',encoder=encoder)
                agent.save(p)
                loaded=DQNAgent.load(p,hidden_size=64,device='cpu')
                self.assertEqual(loaded.encoder,encoder)
                self.assertEqual(loaded.input_size,size)
                other=DQN_ENCODER if encoder==LEGACY_DQN_ENCODER else LEGACY_DQN_ENCODER
                with self.assertRaises(ValueError): DQNAgent.load(p,hidden_size=64,device='cpu',encoder=other)
