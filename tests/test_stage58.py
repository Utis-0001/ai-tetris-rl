"""Current model, training, import and single-game integration checks."""
import hashlib
import json
import os
import tempfile
import unittest
import importlib.util
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

from game import Game
from rl.dqn import OBS_SIZE, obs_size, vectorize
from rl.dqn_config import DQN_ENCODER
from rl.env import REWARD_VERSION, reward_for_saved_run
from rl.lab_archives import import_lab_zip, read_verified_archive
from rl.q_learning import QLearningAgent
from rl.state_encoder import ENCODER_VERSION, encode_state
from rl.training_lab_core import LabSettings
from single_ai import SingleAI, current_models


class Stage58Tests(unittest.TestCase):
    def test_current_encoders_and_masks(self):
        game = Game(seed=12)
        obs = game.observation()
        self.assertEqual(len(encode_state(obs)), 13)
        self.assertEqual(len(vectorize(obs)), OBS_SIZE)
        self.assertEqual(OBS_SIZE, 453)
        agent = QLearningAgent()
        state = encode_state(obs)
        before = len(agent.q_table)
        self.assertIn(agent.choose_action(state, allowed_actions=game.legal_actions()), game.legal_actions())
        self.assertEqual(len(agent.q_table), before)
        with self.assertRaises(ValueError):
            agent.choose_action(state)
        with self.assertRaises(ValueError):
            vectorize(obs, encoder='tetris-dqn-board-v1')
        with self.assertRaises(ValueError):
            obs_size('tetris-dqn-board-v1')

    def test_old_reward_and_encoder_rejected(self):
        with self.assertRaises(ValueError):
            reward_for_saved_run({'runtime': {'reward_version': 'lock-and-new-holes-v2'}})
        with self.assertRaises(ValueError):
            QLearningAgent(encoder_version='tetris-tabular-v2')
        with tempfile.TemporaryDirectory() as temp:
            payload = QLearningAgent().model_payload(training_config={'policy_variant': 'Q'})
            payload['training_config']['policy_variant'] = 'B2'
            file = Path(temp) / 'old.json'
            file.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaises(ValueError):
                QLearningAgent.load(file)
        self.assertEqual(reward_for_saved_run({'runtime': {'reward_version': REWARD_VERSION}}).__class__.__name__, 'RewardConfig')

    def test_short_train_archive_and_read_only_single_ai(self):
        from rl import training_lab_worker as worker
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(worker, 'OUTPUT_ROOT', root):
                folder = worker.run(LabSettings(model_name='Smoke Q', episodes=1,
                                                eval_episodes=1, max_steps=3000, visualize=False), 'lab_stage58_test')
            archive = folder / 'lab_stage58_test.zip'
            _, summary = read_verified_archive(archive)
            self.assertEqual(summary['variants'], ['Q'])
            self.assertEqual(summary['encoder'], ENCODER_VERSION)
            models = current_models(root)
            self.assertEqual(len(models), 1)
            before = hashlib.sha256(models[0][2].read_bytes()).hexdigest()
            ai = SingleAI(*models[0])
            game = Game(seed=29)
            for _ in range(20):
                if game.game_over:
                    break
                action = ai.action(game)
                self.assertIn(action, game.legal_actions())
                game.act(action)
                game.update(.1)
            self.assertEqual(hashlib.sha256(models[0][2].read_bytes()).hexdigest(), before)
            self.assertEqual(ai.details()['model_name'], 'Smoke Q')
            imported = import_lab_zip(archive, root=root)
            self.assertTrue((imported / 'model_Q.json').is_file())
            bad = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
            bad['encoder'] = 'tetris-tabular-v2'
            with self.assertRaises(ValueError):
                SingleAI(folder, bad, folder / 'model_Q.json')

    @unittest.skipUnless(importlib.util.find_spec("pygame"), "pygame unavailable")
    def test_single_player_screen_and_ai_score(self):
        import pygame
        from main import App
        from storage import Store
        pygame.init()
        try:
            with tempfile.TemporaryDirectory() as temp:
                app = App(pygame.display.set_mode((1000, 720)), store=Store(Path(temp)))
                app.choose_single()
                self.assertEqual(app.mode, 'single_choice')
                app.draw()
                app.start()
                self.assertEqual(app.mode, 'play')
                app.draw()
                app.pause(); self.assertEqual(app.mode, 'pause')
                app.draw()
                app.resume(); self.assertEqual(app.mode, 'play')
                app.ai = type('FakeAI', (), {
                    'name': 'Q smoke', 'algorithm': 'tabular_q_learning',
                    'action': lambda self, g: g.legal_actions()[0],
                    'details': lambda self: dict(algorithm='tabular_q_learning', reward=REWARD_VERSION,
                                                 hyperparameters={}, episodes=1, timesteps=1)})()
                app.update(.2)
                app.games[0].score = 100
                app.games[0].game_over = True
                app.finish()
                self.assertEqual(app.mode, 'result')
                app.draw()
                self.assertEqual(app.store.scores()[0]['type'], 'ai')
                self.assertEqual(app.store.scores()[0]['model']['algorithm'], 'tabular_q_learning')
                app.show('scores'); app.draw()
                app.model(app.store.scores()[0]); app.draw()
        finally:
            pygame.quit()

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'),
                         'DQN dependencies unavailable')
    @unittest.skipUnless(importlib.util.find_spec("pygame"), "pygame unavailable")
    def test_dqn_short_train_load_and_play(self):
        import pygame
        from main import App
        from storage import Store
        from rl import training_lab_worker as worker
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(worker, 'OUTPUT_ROOT', root):
                folder = worker.run(LabSettings(algorithm='dqn', model_name='Smoke DQN',
                                                episodes=1, eval_episodes=1, max_steps=3000, visualize=False,
                                                dqn_device='cpu', dqn_hidden_size=64,
                                                dqn_batch_size=4, dqn_buffer_size=128,
                                                dqn_warmup=4, dqn_target_update=8),
                                    'lab_stage58_dqn_test')
            _, summary = read_verified_archive(folder / 'lab_stage58_dqn_test.zip')
            self.assertEqual(summary['encoder'], DQN_ENCODER)
            model = current_models(root)[0]
            before = hashlib.sha256(model[2].read_bytes()).hexdigest()
            pygame.init()
            try:
                app = App(pygame.display.set_mode((1000, 720)), store=Store(root / 'scores'))
                app.start_ai(model)
                self.assertEqual(app.mode, 'play')
                app.draw()
                app.pause(); app.draw(); app.restart()
                self.assertEqual(app.mode, 'play')
                app.ai_speed = 64
                for _ in range(1000):
                    if app.mode != 'play':
                        break
                    app.update(.1)
                self.assertEqual(app.mode, 'result')
                self.assertEqual(app.store.scores()[0]['type'], 'ai')
                self.assertEqual(app.store.scores()[0]['name'], 'Smoke DQN')
                self.assertEqual(hashlib.sha256(model[2].read_bytes()).hexdigest(), before)
            finally:
                pygame.quit()


if __name__ == '__main__':
    unittest.main()
