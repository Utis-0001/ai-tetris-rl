"""Stage 3 state, Bellman update, deterministic training and safe output tests."""

import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rl.env import ACTIONS, TetrisEnv
from rl.q_learning import MAX_MODEL_BYTES, MODEL_SCHEMA, QLearningAgent
from rl.run_q_learning import (
    TrainingOptions, _output_directory, evaluate_policy, export_evaluation,
    export_training, run_training, train_q_learning,
)
from rl.state_encoder import (ENCODER_VERSION, LEGACY_ENCODER_VERSION, STATE_FIELDS,
                              encode_state, valid_state)


class StateEncoderTests(unittest.TestCase):
    def test_deterministic_discrete_observation(self):
        env = TetrisEnv(seed=10)
        a = encode_state(env.observation())
        self.assertEqual(a, encode_state(env.observation()))
        self.assertEqual(len(a), len(STATE_FIELDS))
        self.assertTrue(valid_state(a))
        self.assertTrue(all(type(value) is int for value in a))

    def test_compressed_feature_thresholds(self):
        env = TetrisEnv(seed=10)
        obs = env.observation()
        obs.update(piece="O", x=-1, y=19, rotation=3, holes=100,
                   aggregate_height=250, max_height=20, bumpiness=100,
                   hold_used=True)
        state = encode_state(obs)
        self.assertEqual(state[1:9], (0, 4, 3, 2, 3, 2, 2, 1))
        self.assertTrue(valid_state(state))

    def test_even_five_by_five_position_bands(self):
        observation = TetrisEnv(seed=12).observation()
        for x in range(10):
            for y in range(20):
                state = encode_state({**observation, 'x': x, 'y': y})
                self.assertEqual(state[1], x // 2, (x, y))
                self.assertEqual(state[2], y // 4, (x, y))
        # Spawn coordinates can be negative; the last band also clamps overflow.
        self.assertEqual(encode_state({**observation, 'x': -2, 'y': -4})[1:3], (0, 0))
        self.assertEqual(encode_state({**observation, 'x': 10, 'y': 20})[1:3], (4, 4))
        self.assertEqual(ENCODER_VERSION, 'tetris-tabular-v3')

    def test_legacy_encoder_keeps_original_band_boundaries(self):
        observation = TetrisEnv(seed=12).observation()
        observation = {**observation, 'x': 3, 'y': 10}
        old = encode_state(observation, version=LEGACY_ENCODER_VERSION)
        new = encode_state(observation)
        self.assertEqual(old[1:3], (2, 1))
        self.assertEqual(new[1:3], (1, 2))
        self.assertTrue(valid_state(old, version=LEGACY_ENCODER_VERSION))
        self.assertFalse(valid_state((*old[:2], 4, *old[3:]), version=LEGACY_ENCODER_VERSION))
        with self.assertRaises(ValueError):
            encode_state(observation, version='unknown-encoder')

    def test_invalid_data_and_states(self):
        obs = TetrisEnv(seed=1).observation()
        for key, value in (("piece", "Q"), ("x", True), ("rotation", -1),
                           ("holes", -4), ("hold_used", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                encode_state({**obs, key: value})
        self.assertFalse(valid_state([False] * len(STATE_FIELDS)))
        self.assertFalse(valid_state((0, 1)))

    def test_steps_reflected_in_encoding(self):
        env = TetrisEnv(seed=12)
        before = encode_state(env.observation())
        after, *_ = env.step("drop")
        self.assertNotEqual(before, encode_state(after))


class TabularAgentTests(unittest.TestCase):
    def setUp(self):
        self.state = encode_state(TetrisEnv(seed=9).observation())
        self.next_state = encode_state(TetrisEnv(seed=11).observation())
        if self.next_state == self.state:
            # Force a known valid distinct state for the numerical test.
            vals = list(self.state)
            vals[8] = 1 - vals[8]
            self.next_state = tuple(vals)

    def test_bellman_update_without_bootstrap_for_terminal(self):
        agent = QLearningAgent(alpha=0.5, gamma=0.9)
        agent.q_table[self.next_state] = [3.0] * len(ACTIONS)
        err = agent.update(self.state, "left", 2.0, self.next_state,
                           terminated=False)
        self.assertAlmostEqual(err, 4.7)
        self.assertAlmostEqual(agent.q_table[self.state][ACTIONS.index("left")], 2.35)
        agent.update(self.state, "left", -10.0, self.next_state, terminated=True)
        self.assertAlmostEqual(agent.q_table[self.state][ACTIONS.index("left")], -3.825)
        self.assertEqual(agent.updates, 2)

    def test_greedy_action_and_seeded_tie_breaking(self):
        a, b = QLearningAgent(seed=31), QLearningAgent(seed=31)
        self.assertEqual([a.choose_action(self.state) for _ in range(30)],
                         [b.choose_action(self.state) for _ in range(30)])
        a.q_table[self.state] = [0.0] * len(ACTIONS)
        a.q_table[self.state][ACTIONS.index("drop")] = 99.0
        self.assertEqual(a.choose_action(self.state, epsilon=0.0), "drop")
        self.assertGreater(len(set(b.choose_action(self.state, epsilon=1.0)
                                   for _ in range(100))), 1)

    def test_policy_evaluation_does_not_mutate_table_or_rng(self):
        agent = QLearningAgent(seed=10)
        agent.update(self.state, "drop", 1.0, self.next_state, terminated=False)
        state = agent.rng.getstate()
        snapshot = {k: v[:] for k, v in agent.q_table.items()}
        a = evaluate_policy(agent, episodes=3, seed=1200, max_steps=200)
        b = evaluate_policy(agent, episodes=3, seed=1200, max_steps=200)
        self.assertEqual(a, b)
        self.assertEqual(agent.q_table, snapshot)
        self.assertEqual(agent.updates, 1)
        self.assertEqual(agent.rng.getstate(), state)

    def test_reject_invalid_parameters(self):
        with self.assertRaises(ValueError):
            QLearningAgent(alpha=0)
        with self.assertRaises(ValueError):
            QLearningAgent(gamma=float("nan"))
        with self.assertRaises(ValueError):
            QLearningAgent(seed=True)
        agent = QLearningAgent()
        for epsilon in (-1.0, 2.0, float("nan")):
            with self.assertRaises(ValueError):
                agent.choose_action(self.state, epsilon=epsilon)
        with self.assertRaises(ValueError):
            agent.update(self.state, "drop", float("inf"), self.next_state,
                         terminated=True)
        with self.assertRaises(ValueError):
            agent.update(self.state, "drop", 1.0, self.next_state,
                         terminated=1)

    def test_limited_q_table_growth(self):
        agent = QLearningAgent()
        with patch("rl.q_learning.MAX_STATES", 0):
            with self.assertRaises(MemoryError):
                agent.update(self.state, "drop", 1.0, self.next_state,
                             terminated=False)

    def test_json_roundtrip_and_safe_schema(self):
        agent = QLearningAgent(alpha=0.25, gamma=0.9, seed=12)
        agent.update(self.state, "right", 3.5, self.next_state, terminated=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            agent.save(path, training_config={"episodes": 3})
            restored, config = QLearningAgent.load(path)
            self.assertEqual(config, {"episodes": 3})
            self.assertEqual(restored.q_table, agent.q_table)
            self.assertEqual(restored.updates, agent.updates)
            with self.assertRaises(FileExistsError):
                agent.save(path, training_config={})
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["encoder"] = "tetris-tabular-v999"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                QLearningAgent.load(path)

    def test_legacy_q_table_still_loads_and_uses_v1_during_evaluation(self):
        agent = QLearningAgent(encoder_version=LEGACY_ENCODER_VERSION, seed=14)
        obs = TetrisEnv(seed=9).observation()
        old_state = encode_state(obs, version=LEGACY_ENCODER_VERSION)
        agent.update(old_state, 'drop', 1.5, old_state, terminated=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'legacy_model.json'
            agent.save(path, training_config={'episodes': 3})
            loaded, config = QLearningAgent.load(path)
            self.assertEqual(config, {'episodes': 3})
            self.assertEqual(loaded.encoder_version, LEGACY_ENCODER_VERSION)
            self.assertEqual(loaded.q_table, agent.q_table)
            before = dict(loaded.q_table)
            evaluate_policy(loaded, episodes=2, seed=200_001, max_steps=100)
            self.assertEqual(loaded.q_table, before)
            self.assertEqual(loaded.model_payload(training_config={})['encoder'], LEGACY_ENCODER_VERSION)

    def test_reject_unsafe_or_duplicate_model_rows(self):
        agent = QLearningAgent()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            good = agent.model_payload(training_config={})
            bad_items = [
                {**good, "actions": list(reversed(ACTIONS))},
                {**good, "q_table": [[[0] * len(STATE_FIELDS), [float("nan")] * len(ACTIONS)]]},
                {**good, "q_table": [[[0] * len(STATE_FIELDS), [0.0] * len(ACTIONS)]] * 2},
                {**good, "updates": True},
                {**good, "schema": MODEL_SCHEMA + "_other"},
            ]
            for data in bad_items:
                with self.subTest(error=data):
                    path.write_text(json.dumps(data), encoding="utf-8")
                    with self.assertRaises((ValueError, TypeError)):
                        QLearningAgent.load(path)
            with patch("rl.q_learning.MAX_MODEL_BYTES", 32):
                path.write_text("x" * 33, encoding="utf-8")
                with self.assertRaises(ValueError):
                    QLearningAgent.load(path)


class TrainingAndExportTests(unittest.TestCase):
    def test_training_config_validation_and_epsilon_schedule(self):
        config = TrainingOptions(episodes=3, eval_episodes=2, seed=9,
                                 eval_seed=20, epsilon_decay_episodes=2)
        self.assertEqual(config.epsilon_at(0), 1)
        self.assertAlmostEqual(config.epsilon_at(1), 0.525)
        self.assertAlmostEqual(config.epsilon_at(2), 0.05)
        self.assertAlmostEqual(config.epsilon_at(10), 0.05)
        invalid = ({"episodes": 0}, {"episodes": True}, {"alpha": 0.0},
                   {"gamma": 2.0}, {"epsilon_start": -0.1},
                   {"epsilon_end": 1.5}, {"max_steps": -1},
                   {"eval_seed": 42}, {"frame_dt": 5.0},
                   {"epsilon_decay_episodes": 0})
        for params in invalid:
            with self.subTest(params=params), self.assertRaises(ValueError):
                TrainingOptions(**params)

    def test_deterministic_training_and_eval(self):
        opts = TrainingOptions(episodes=5, eval_episodes=3, seed=11,
                               eval_seed=300, max_steps=200, epsilon_decay_episodes=3)
        a = run_training(opts)
        b = run_training(opts)
        self.assertEqual(a[1:], b[1:])
        self.assertEqual(a[0].q_table, b[0].q_table)
        self.assertEqual(a[0].updates, sum(r["steps"] for r in a[1]))
        self.assertEqual(len(a[1]), 5)
        self.assertEqual(len(a[2]), 3)
        self.assertEqual(len(a[3]), 3)
        self.assertEqual(a[4]["encoder"], ENCODER_VERSION)
        self.assertEqual(a[4]["training_config"], vars(opts))

    def test_training_and_baseline_same_eval_seeds(self):
        opts = TrainingOptions(episodes=2, eval_episodes=3, seed=15,
                               eval_seed=1000, max_steps=120)
        result = run_training(opts)
        self.assertEqual([r["environment_seed"] for r in result[2]],
                         [r["environment_seed"] for r in result[3]])
        self.assertEqual(result[4]["evaluation"]["episodes"], 3)
        self.assertEqual(result[4]["random_baseline_same_seeds"]["episodes"], 3)

    def test_export_no_overwrite_and_round_trip(self):
        opts = TrainingOptions(episodes=3, eval_episodes=2, seed=8,
                               eval_seed=1000, max_steps=100)
        agent, train, eva, baseline, summary = run_training(opts)
        with tempfile.TemporaryDirectory() as tmp:
            # Exercise the same directory checks without touching the real project.
            root = Path(tmp)
            with patch("rl.run_q_learning.__file__", str(root / "rl" / "run_q_learning.py")):
                destination = root / "training_outputs" / "test_A1"
                created = export_training(destination, agent=agent, options=opts,
                                          training=train, evaluation=eva,
                                          baseline=baseline, summary=summary)
                self.assertEqual(created, destination)
                self.assertTrue((created / "model.json").exists())
                with (created / "train_episodes.csv").open(encoding="utf-8") as stream:
                    self.assertEqual(len(stream.readlines()), opts.episodes + 1)
                loaded, saved_config = QLearningAgent.load(created / "model.json")
                self.assertEqual(saved_config, vars(opts))
                self.assertEqual(loaded.q_table, agent.q_table)
                with self.assertRaises(FileExistsError):
                    export_training(destination, agent=agent, options=opts,
                                    training=train, evaluation=eva,
                                    baseline=baseline, summary=summary)
                with self.assertRaises(ValueError):
                    _output_directory(root / "data" / "danger")
                with self.assertRaises(ValueError):
                    _output_directory(root / "training_outputs")
                dest2 = root / "training_outputs" / "independent"
                export_evaluation(dest2, rows=eva, summary=summary)
                self.assertTrue((dest2 / "eval_episodes.csv").exists())

    def test_loaded_model_eval_matches_training_eval(self):
        opts = TrainingOptions(episodes=4, eval_episodes=3, seed=1,
                               eval_seed=200, max_steps=180)
        agent, _, eval_rows, _, _ = run_training(opts)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "m.json"
            agent.save(file, training_config=vars(opts))
            loaded, params = QLearningAgent.load(file)
            self.assertEqual(TrainingOptions(**params), opts)
            re_eval, _ = evaluate_policy(loaded, episodes=opts.eval_episodes,
                                         seed=opts.eval_seed, max_steps=opts.max_steps,
                                         frame_dt=opts.frame_dt)
            self.assertEqual(re_eval, eval_rows)

    def test_no_visual_dependency(self):
        import inspect
        import rl.q_learning as q_module
        import rl.run_q_learning as runner
        self.assertNotIn("pygame", inspect.getsource(q_module).lower())
        self.assertNotIn("import pygame", inspect.getsource(runner).lower())


if __name__ == "__main__":
    unittest.main()
