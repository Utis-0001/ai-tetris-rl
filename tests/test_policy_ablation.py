"""Stage 4B controlled B0/B1/B2 tests; never touch player data."""
import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rl.env import ACTIONS, TetrisEnv
from rl.policy_variants import POLICIES, choose_policy_action, legal_actions
from rl.q_learning import QLearningAgent
from rl.run_policy_ablation import (
    _guard_eval_seeds, _load_model, compare_existing_model,
    compare_trained_models, evaluate_variant, export_results, train_variant,
)
from rl.run_q_learning import TrainingOptions, evaluate_policy, train_q_learning
from rl.state_encoder import encode_state


class ActionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.env = TetrisEnv(seed=42, max_steps=150)
        self.state = encode_state(self.env.observation())
        self.agent = QLearningAgent(seed=31)

    def test_policy_names(self):
        self.assertEqual(POLICIES, ('B0', 'B1', 'B2'))
        self.assertEqual(len(ACTIONS), 8)

    def test_b0_matches_stage3_policy_rng_exactly(self):
        rng_a, rng_b = random.Random(10), random.Random(10)
        for epsilon in (0.0, 0.2, 1.0):
            for _ in range(200):
                self.assertEqual(
                    choose_policy_action(self.agent, self.state, policy='B0',
                                         epsilon=epsilon, rng=rng_a),
                    self.agent.choose_action(self.state, epsilon=epsilon, rng=rng_b))

    def test_b1_changes_only_greedy_noop_ties(self):
        self.agent.q_table[self.state] = [0.] * len(ACTIONS)
        rng = random.Random(42)
        actions = [choose_policy_action(self.agent, self.state, policy='B1',
                                        epsilon=0., rng=rng) for _ in range(1000)]
        self.assertNotIn('noop', actions)
        self.assertGreater(len(set(actions)), 1)
        self.agent.q_table[self.state][ACTIONS.index('noop')] = 1.
        for _ in range(10):
            self.assertEqual(choose_policy_action(self.agent, self.state,
                             policy='B1', epsilon=0.), 'noop')
        exploratory = [choose_policy_action(self.agent, self.state, policy='B1',
                       epsilon=1.0, rng=random.Random(i)) for i in range(500)]
        self.assertIn('noop', exploratory)

    def test_b2_validity_matches_real_game_actions(self):
        # Compare to deep-copied Game.act (not the original Game, which must
        # remain untouched). Cover changing positions, rotations, hold usage.
        for seed in range(6):
            env = TetrisEnv(seed=seed, max_steps=140)
            rng = random.Random(seed + 500)
            for step in range(100):
                if env.game.game_over:
                    break
                before = env.observation()
                possible = legal_actions(env.game)
                self.assertIn('noop', possible)
                self.assertIn('drop', possible)
                for action in ACTIONS:
                    game_copy = copy.deepcopy(env.game)
                    actual_valid = game_copy.act(action) is not False
                    self.assertEqual(action in possible, actual_valid,
                                     (seed, step, action, before))
                self.assertEqual(env.observation(), before)
                env.step(rng.choice(ACTIONS))
                if env._finished:
                    break

    def test_b2_masks_known_invalid_hold_and_o_rotation(self):
        # Locate an O piece deterministically, no mutable original tests.
        env = next(TetrisEnv(seed=i) for i in range(100)
                   if TetrisEnv(seed=i).game.kind == 'O')
        allowed = legal_actions(env.game)
        self.assertNotIn('cw', allowed)
        self.assertNotIn('ccw', allowed)
        env.step('hold')
        self.assertNotIn('hold', legal_actions(env.game))
        self.assertFalse(env.game.game_over)

    def test_b2_never_selects_invalid_actions(self):
        # Forced highest Q-value for invalid hold; policy must avoid it.
        self.env.step('hold')
        state = encode_state(self.env.observation())
        values = [0.] * len(ACTIONS)
        values[ACTIONS.index('hold')] = 100.
        self.agent.q_table[state] = values
        chosen = [choose_policy_action(self.agent, state, policy='B2',
                  epsilon=0., rng=random.Random(i), game=self.env.game)
                  for i in range(100)]
        self.assertNotIn('hold', chosen)
        self.assertTrue(set(chosen).issubset(set(legal_actions(self.env.game))))

    def test_masked_bootstrap_restricts_next_max(self):
        state = self.state
        env2 = TetrisEnv(seed=17)
        other = encode_state(env2.observation())
        if other == state:
            self.skipTest('need different state')
        self.agent.q_table[other] = [0.] * len(ACTIONS)
        self.agent.q_table[other][ACTIONS.index('hold')] = 100.
        self.agent.q_table[other][ACTIONS.index('drop')] = 2.
        self.agent.gamma = 1.
        self.agent.alpha = 1.
        self.agent.update(state, 'left', 0., other, terminated=False,
                          next_allowed_actions=('drop',))
        self.assertEqual(self.agent.q_table[state][ACTIONS.index('left')], 2.)
        self.agent.update(state, 'right', 0., other, terminated=False)
        self.assertEqual(self.agent.q_table[state][ACTIONS.index('right')], 100.)
        for allowed in ((), ('unknown',), ('drop', 'drop'), ['drop']):
            with self.subTest(allowed=allowed), self.assertRaises(ValueError):
                self.agent.update(state, 'drop', 0., other, terminated=False,
                                  next_allowed_actions=allowed)

    def test_validate_parameters(self):
        with self.assertRaises(ValueError):
            choose_policy_action(self.agent, self.state, policy='B9')
        for epsilon in (True, -1., float('nan'), 2.):
            with self.assertRaises(ValueError):
                choose_policy_action(self.agent, self.state,
                                     policy='B1', epsilon=epsilon)
        with self.assertRaises(ValueError):
            choose_policy_action(self.agent, self.state, policy='B2')
        with self.assertRaises(TypeError):
            legal_actions(None)


class AblationExperimentTests(unittest.TestCase):
    def setUp(self):
        self.options = TrainingOptions(episodes=4, eval_episodes=3,
            seed=81, eval_seed=8000, max_steps=150, epsilon_decay_episodes=3)

    def test_b0_training_exact_stage3_regression(self):
        a, rows, metrics = train_variant(self.options, variant='B0')
        b, old_rows, old_metrics = train_q_learning(self.options)
        self.assertEqual(rows, old_rows)
        self.assertEqual(metrics, old_metrics)
        self.assertEqual(a.q_table, b.q_table)
        self.assertEqual(a.updates, b.updates)

    def test_b0_evaluation_exact_stage3_regression(self):
        agent, _, _ = train_q_learning(self.options)
        rows, _, stats = evaluate_variant(agent, self.options, variant='B0',
            episodes=3, seed=9000)
        old_rows, old_stats = evaluate_policy(agent, episodes=3, seed=9000,
            max_steps=self.options.max_steps, frame_dt=self.options.frame_dt)
        for row, old in zip(rows, old_rows):
            for key, val in old.items():
                self.assertEqual(row[key], val)
        for key, val in old_stats.items():
            mapped = "mean_total_reward" if key == "mean_reward" else key
            if isinstance(val, float):
                self.assertAlmostEqual(stats[mapped], val, places=3)
            else:
                self.assertEqual(stats[mapped], val)

    def test_all_variants_deterministic_and_separate(self):
        for policy in POLICIES:
            agent_a, rows_a, stats_a = train_variant(self.options, variant=policy)
            agent_b, rows_b, stats_b = train_variant(self.options, variant=policy)
            self.assertEqual(agent_a.q_table, agent_b.q_table)
            self.assertEqual(rows_a, rows_b)
            self.assertEqual(stats_a, stats_b)
            self.assertEqual(agent_a.updates, sum(row['steps'] for row in rows_a))

    def test_same_model_replay_has_no_q_updates(self):
        agent, _, _ = train_q_learning(self.options)
        snapshot = copy.deepcopy(agent.q_table)
        random_before = agent.rng.getstate()
        a = compare_existing_model(agent, self.options, episodes=3, seed=9000)
        b = compare_existing_model(agent, self.options, episodes=3, seed=9000)
        self.assertEqual(a, b)
        self.assertEqual(agent.q_table, snapshot)
        self.assertEqual(agent.rng.getstate(), random_before)
        self.assertEqual(agent.updates, sum(row['steps'] for row in train_variant(self.options, variant='B0')[1]))
        self.assertEqual(set(a[2]), set(POLICIES))
        self.assertEqual(len(a[0]), 9)
        self.assertEqual(len(a[1]), 24)
        self.assertEqual([r['environment_seed'] for r in a[0][:3]],
                         [r['environment_seed'] for r in a[0][3:6]])
        self.assertEqual([r['environment_seed'] for r in a[0][:3]],
                         [r['environment_seed'] for r in a[0][6:]])

    def test_train_compare_all_three_same_heldout_seeds(self):
        a = compare_trained_models(self.options)
        agents, trains, tstats, eval_rows, actions, results = a
        self.assertEqual(set(agents), set(POLICIES))
        self.assertEqual(set(results), set(POLICIES))
        self.assertEqual(len(eval_rows), 9)
        self.assertEqual(len(actions), 24)
        for name in POLICIES:
            self.assertEqual(len(trains[name]), 4)
            self.assertEqual(tstats[name]['episodes'], 4)
            self.assertEqual(results[name]['episodes'], 3)
        self.assertEqual([r['environment_seed'] for r in eval_rows[:3]],
                         [r['environment_seed'] for r in eval_rows[3:6]])

    def test_heldout_seed_guards(self):
        for start in (81, 83, 8000, 8001):
            with self.assertRaises(ValueError):
                _guard_eval_seeds(self.options, start, 3)
        _guard_eval_seeds(self.options, 9000, 3)
        with self.assertRaises(ValueError):
            _guard_eval_seeds(self.options, 9000, True)

    def test_export_models_tagged_and_no_overwrite(self):
        agents, trains, _, eval_rows, actions, metrics = compare_trained_models(self.options)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch('rl.run_q_learning.__file__', str(root / 'rl' / 'run_q_learning.py')):
                dest = root / 'training_outputs' / 'ablation'
                exported = export_results(dest, mode='train', summary={'results': metrics},
                    eval_rows=eval_rows, action_rows=actions, agents=agents,
                    training_rows=trains, options=self.options)
                self.assertEqual(dest, exported)
                self.assertTrue((dest / 'summary.json').is_file())
                self.assertTrue((dest / 'action_counts.csv').is_file())
                for policy in POLICIES:
                    self.assertTrue((dest / f'train_episodes_{policy}.csv').is_file())
                    agent, options, variant = _load_model(dest / f'model_{policy}.json')
                    self.assertEqual(variant, policy)
                    self.assertEqual(options, self.options)
                    self.assertEqual(agent.q_table, agents[policy].q_table)
                    # Stage 3 runner must NOT silently infer B0 for these models.
                    _, config = QLearningAgent.load(dest / f'model_{policy}.json')
                    with self.assertRaises(TypeError):
                        TrainingOptions(**config)
                with self.assertRaises(FileExistsError):
                    export_results(dest, mode='train', summary={}, eval_rows=[], action_rows=[],
                                   agents=agents, training_rows=trains, options=self.options)
                with self.assertRaises(ValueError):
                    export_results(root / 'data' / 'unsafe', mode='replay',
                                   summary={}, eval_rows=[], action_rows=[])

    def test_no_visual_dependency(self):
        import inspect
        import rl.policy_variants as pv
        import rl.run_policy_ablation as runner
        self.assertNotIn('import pygame', inspect.getsource(pv).lower())
        self.assertNotIn('import pygame', inspect.getsource(runner).lower())


class VisualExperimentTests(unittest.TestCase):
    """Visual observation cannot become a hidden source of Q-learning updates."""

    class FakeViewer:
        def __init__(self):
            self.samples = []

        def show(self, game, *, policy, phase, episode, action, epsilon=0.):
            self.samples.append((policy, phase, episode, action,
                                 game.score, game.lines, game.pieces, epsilon))
            return True

    def test_visual_speed_validation_and_render_skip(self):
        from rl.visualizer import visual_timing
        self.assertEqual(visual_timing(8, .1), (2, 40))
        self.assertEqual(visual_timing(1, .1), (1, 10))
        self.assertEqual(visual_timing(32, .1), (6, 53))
        for speed in (0, -.1, 65, float('nan'), True, float('inf')):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                visual_timing(speed, .1)

    def test_viewer_import_is_lazy_no_pygame_dependency(self):
        import subprocess
        import sys
        test = "import sys; import rl.visualizer; assert 'pygame' not in sys.modules"
        result = subprocess.run([sys.executable, '-c', test], capture_output=True,
                                text=True, cwd=Path(__file__).parents[1], timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_visualize_selected_train_episodes_does_not_change_model(self):
        opts = TrainingOptions(episodes=5, eval_episodes=2, seed=81,
                               eval_seed=8000, max_steps=130,
                               epsilon_decay_episodes=3)
        for policy in POLICIES:
            normal_agent, normal_rows, normal_stats = train_variant(opts, variant=policy)
            viewer = self.FakeViewer()
            visual_agent, visual_rows, visual_stats = train_variant(
                opts, variant=policy, viewer=viewer, watch_every=2)
            self.assertEqual(visual_agent.q_table, normal_agent.q_table)
            self.assertEqual(visual_agent.updates, normal_agent.updates)
            self.assertEqual(visual_rows, normal_rows)
            self.assertEqual(visual_stats, normal_stats)
            self.assertEqual({s[2] for s in viewer.samples}, {1, 3, 5})
            self.assertTrue(all(sample[1] == 'train' for sample in viewer.samples))

    def test_visualize_eval_does_not_change_result_or_model(self):
        opts = TrainingOptions(episodes=5, eval_episodes=3, seed=81,
                               eval_seed=8000, max_steps=130,
                               epsilon_decay_episodes=3)
        agent, _, _ = train_variant(opts, variant='B0')
        before_q = copy.deepcopy(agent.q_table)
        before_rng = agent.rng.getstate()
        for policy in POLICIES:
            result = evaluate_variant(agent, opts, variant=policy,
                                      episodes=3, seed=9000)
            viewer = self.FakeViewer()
            visual_result = evaluate_variant(agent, opts, variant=policy,
                                             episodes=3, seed=9000,
                                             viewer=viewer, watch_episodes=1)
            self.assertEqual(visual_result, result)
            self.assertEqual({s[2] for s in viewer.samples}, {1})
            self.assertTrue(all(s[1] == 'eval' for s in viewer.samples))
        self.assertEqual(agent.q_table, before_q)
        self.assertEqual(agent.rng.getstate(), before_rng)


if __name__ == '__main__':
    unittest.main()
