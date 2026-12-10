"""Stage 2 environment, timing, reward, safety, and baseline tests."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from rl.env import ACTIONS, RewardConfig, TetrisEnv
from rl.random_agent import RandomAgent
from rl.run_random import export_results, run_random_baseline


class TetrisEnvTests(unittest.TestCase):
    def test_action_set(self):
        self.assertEqual(ACTIONS, ("noop", "left", "right", "cw", "ccw", "down", "drop", "hold"))

    def test_reset_reproducibility(self):
        a, b = TetrisEnv(seed=81), TetrisEnv(seed=81)
        self.assertEqual(a.reset(), b.reset())
        actions = ("left", "cw", "down", "drop", "hold", "right", "drop")
        for action in actions:
            self.assertEqual(a.step(action), b.step(action))
        self.assertEqual(a.reset(seed=3), b.reset(seed=3))
        self.assertEqual(a.steps, 0)

    def test_reset_reuses_last_seed(self):
        env = TetrisEnv(seed=1)
        obs1, _ = env.reset(seed=12)
        env.step("drop")
        obs2, _ = env.reset()
        self.assertEqual(obs1, obs2)

    def test_observation_is_a_copy(self):
        env = TetrisEnv(seed=4)
        obs = env.observation()
        obs["board"][0][0] = "Z"
        obs["next"].clear()
        self.assertIsNone(env.game.board.grid[0][0])
        self.assertEqual(len(env.observation()["next"]), 2)

    def test_fixed_tick_even_after_hard_drop(self):
        env = TetrisEnv(seed=4, frame_dt=0.1)
        env.step("drop")
        self.assertEqual(env.game.pieces, 1)
        self.assertAlmostEqual(env.game.gravity_elapsed, 0.1)
        self.assertEqual(env.steps, 1)

    def test_invalid_action_penalty_and_no_bool_int_confusion(self):
        env = TetrisEnv(seed=5)
        # At the left boundary, another left movement fails and is penalized.
        for _ in range(20):
            env.game.move(-1)
        _, penalty, _, _, info = env.step("left")
        self.assertFalse(info["valid_action"])
        self.assertAlmostEqual(penalty, -0.052 + info['reward_shaping'])
        # A hard drop with no cleared lines returns 0, but that is valid.
        env.reset(seed=5)
        _, reward, _, _, info = env.step("drop")
        self.assertTrue(info["valid_action"])
        self.assertEqual(info["pieces_locked"], 1)
        self.assertAlmostEqual(reward, env.rewards.step_penalty + info['reward_shaping'])

    def test_line_clear_reward_and_score_separation(self):
        env = TetrisEnv(seed=2)
        g = env.game
        g.kind = "I"
        g.rotation = 0
        g.x = 0
        g.y = 0
        g.board.grid[-1] = [None] * 4 + ["J"] * 6
        obs, reward, terminated, truncated, info = env.step("drop")
        self.assertEqual(info["lines_cleared"], 1)
        self.assertEqual(obs["lines"], 1)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(reward, 10 + env.rewards.step_penalty + info['reward_shaping'])
        self.assertGreater(info["score_delta"], 100)

    def test_topout_terminates_and_blocks_next_step(self):
        env = TetrisEnv(seed=3)
        env.game.board.grid[0] = ["J"] * 10
        env.game.board.grid[1] = ["J"] * 10
        # Force a new spawn via HOLD; top-out is detected by Game._spawn().
        _, reward, terminated, truncated, info = env.step("hold")
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(reward, -6.002 - info['potential_before'])
        with self.assertRaises(RuntimeError):
            env.step("noop")
        env.reset(seed=3)
        self.assertFalse(env.game.game_over)

    def test_truncation_at_budget(self):
        env = TetrisEnv(seed=1, max_steps=2)
        _, _, terminated, truncated, _ = env.step("noop")
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        _, _, terminated, truncated, _ = env.step("noop")
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertFalse(env.game.game_over)
        with self.assertRaises(RuntimeError):
            env.step("noop")

    def test_bad_actions_do_not_mutate_state(self):
        env = TetrisEnv(seed=1)
        before = env.observation()
        with self.assertRaises(ValueError):
            env.step("teleport")
        self.assertEqual(env.observation(), before)
        self.assertEqual(env.steps, 0)

    def test_parameter_validation(self):
        for params in ({"frame_dt": 0}, {"frame_dt": 0.26}, {"frame_dt": float("nan")},
                       {"max_steps": 0}, {"max_steps": True}, {"seed": True}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                TetrisEnv(**params)
        with self.assertRaises(ValueError):
            RewardConfig(line_clear_rewards=(1, 2))
        with self.assertRaises(ValueError):
            RewardConfig(step_penalty=float("inf"))

    def test_no_pygame_imported_by_environment(self):
        import inspect
        import rl.env as env_module
        self.assertNotIn("pygame", inspect.getsource(env_module))


class RandomBaselineTests(unittest.TestCase):
    def test_seeded_agent_is_deterministic(self):
        a, b = RandomAgent(55), RandomAgent(55)
        self.assertEqual([a.choose_action() for _ in range(100)],
                         [b.choose_action() for _ in range(100)])

    def test_baseline_reproducibility(self):
        a = run_random_baseline(episodes=3, seed=10, max_steps=350)
        b = run_random_baseline(episodes=3, seed=10, max_steps=350)
        self.assertEqual(a, b)
        self.assertEqual(len(a[0]), 3)
        self.assertEqual(a[1]["episodes"], 3)

    def test_baseline_export_and_no_overwrite(self):
        results, summary = run_random_baseline(episodes=2, seed=10, max_steps=300)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "random"
            csv_path, json_path = export_results(directory, results, summary)
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8")), summary)
            with csv_path.open(newline="", encoding="utf-8") as source:
                self.assertEqual(len(list(csv.DictReader(source))), 2)
            with self.assertRaises(FileExistsError):
                export_results(directory, results, summary)
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8")), summary)


if __name__ == "__main__":
    unittest.main()
