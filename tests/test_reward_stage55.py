"""Stage 5.5 reward shaping: precise lock events, net new holes, and legacy replay."""
import unittest
from dataclasses import asdict

from rl.env import (
    TetrisEnv, RewardConfig, REWARD_VERSION, LEGACY_REWARD_VERSION,
    reward_for_saved_run,
)
from rl.experiment_metadata import training_provenance
from rl.diagnostics import EpisodeTracker


class Stage55RewardTests(unittest.TestCase):
    def test_noop_and_nonlocking_actions_do_not_earn_piece_bonus(self):
        env = TetrisEnv(seed=1, rewards=RewardConfig.r0())
        _, reward, _, _, info = env.step('noop')
        self.assertEqual(info['pieces_locked'], 0)
        self.assertEqual(info['new_holes'], 0)
        self.assertAlmostEqual(reward, -0.01)

    def test_lock_awards_half_point_without_changing_game_score(self):
        env = TetrisEnv(seed=2, rewards=RewardConfig.r0())
        env.game.kind = 'O'
        env.game.rotation = 0
        env.game.x = 0
        env.game.y = 0
        _, reward, _, _, info = env.step('drop')
        self.assertEqual(info['pieces_locked'], 1)
        self.assertEqual(info['new_holes'], 0)
        self.assertEqual(info['lines_cleared'], 0)
        self.assertAlmostEqual(reward, 0.49)
        # Game score is still the original hard-drop score, not shaped reward.
        self.assertEqual(info['score_delta'], 2 * 18)

    def test_new_holes_are_penalized_per_new_hole(self):
        env = TetrisEnv(seed=3, rewards=RewardConfig.r0())
        g = env.game
        g.kind, g.rotation, g.x, g.y = 'I', 0, 0, 0
        g.board.grid[-1][1] = 'O'
        _, reward, _, _, info = env.step('drop')
        self.assertEqual(info['holes_before'], 0)
        self.assertEqual(info['new_holes'], 3)
        self.assertEqual(info['holes_after'], 3)
        self.assertEqual(info['pieces_locked'], 1)
        self.assertAlmostEqual(reward, -0.11)  # -0.01 +0.5 -3*0.2

    def test_natural_lock_without_hard_drop_also_awards_half_point(self):
        env = TetrisEnv(seed=7, frame_dt=0.1, rewards=RewardConfig.r0())
        g = env.game
        g.kind, g.rotation, g.x, g.y = 'O', 0, 0, 18
        g.lock_elapsed = 0.45
        _, reward, terminated, truncated, info = env.step('noop')
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info['pieces_locked'], 1)
        self.assertEqual(info['new_holes'], 0)
        self.assertAlmostEqual(reward, 0.49)

    def test_legacy_reward_has_original_drop_value(self):
        env = TetrisEnv(seed=8, rewards=RewardConfig.legacy())
        g = env.game
        g.kind, g.rotation, g.x, g.y = 'O', 0, 0, 0
        _, reward, _, _, info = env.step('drop')
        self.assertEqual(info['pieces_locked'], 1)
        self.assertAlmostEqual(reward, -0.01)

    def test_existing_holes_are_not_penalized_again(self):
        env = TetrisEnv(seed=4, rewards=RewardConfig.r0())
        env.game.board.grid[-2][0] = 'J'
        # A hole under column 0 already exists before this step.
        _, reward, _, _, info = env.step('noop')
        self.assertEqual(info['holes_before'], 1)
        self.assertEqual(info['holes_after'], 1)
        self.assertEqual(info['new_holes'], 0)
        self.assertAlmostEqual(reward, -0.01)

    def test_hole_removal_is_not_rewarded(self):
        env = TetrisEnv(seed=5, rewards=RewardConfig.r0())
        env.game.board.grid[-2][0] = 'J'
        env.game.board.grid[-1][1] = 'O'
        # Fill some low cells; no bonus should be created when holes decrease.
        env.game.kind, env.game.rotation, env.game.x, env.game.y = 'O', 0, 2, 0
        _, reward, _, _, info = env.step('drop')
        self.assertEqual(info['new_holes'], max(0, info['holes_after'] - info['holes_before']))
        self.assertAlmostEqual(reward, -0.01 + 0.5 - 0.2 * info['new_holes'])

    def test_legacy_weights_on_old_saved_summary(self):
        new = training_provenance(algorithm='q_learning', encoder='tetris-tabular-v2')
        self.assertEqual(new['reward_version'], REWARD_VERSION)
        self.assertEqual(new['reward_config'], asdict(RewardConfig()))
        self.assertEqual(reward_for_saved_run({'runtime': new}), RewardConfig())
        self.assertEqual(reward_for_saved_run({'runtime': {'piece_randomizer': 'uniform-v1'}}),
                         RewardConfig.legacy())
        self.assertEqual(reward_for_saved_run({}), RewardConfig.legacy())
        self.assertAlmostEqual(RewardConfig.legacy().piece_lock_reward, 0.0)
        self.assertAlmostEqual(RewardConfig.legacy().new_hole_penalty, 0.0)
        with self.assertRaises(ValueError):
            reward_for_saved_run({'runtime': {'reward_version': 'bad-version'}})
        with self.assertRaises(ValueError):
            RewardConfig(new_hole_penalty=float('nan'))

    def test_reward_tracker_components_equal_environment_rewards(self):
        env = TetrisEnv(seed=6, rewards=RewardConfig.r0())
        g = env.game
        g.kind, g.rotation, g.x, g.y = 'I', 0, 0, 0
        g.board.grid[-1][1] = 'O'
        obs, reward, terminated, _, info = env.step('drop')
        tracker = EpisodeTracker(policy='q_learning', rewards=env.rewards)
        tracker.observe('drop', reward=reward, info=info, obs_after=obs,
                        terminated=terminated, state_known=False, greedy_tied=True)
        row = tracker.row(1, 6, g.score, g.lines, g.pieces, terminated, False)
        self.assertAlmostEqual(row['reward_lock'], 0.5)
        self.assertAlmostEqual(row['reward_new_holes'], -0.6)
        self.assertAlmostEqual(row['total_reward'], reward)


if __name__ == '__main__':
    unittest.main()
