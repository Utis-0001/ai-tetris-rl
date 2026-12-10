"""Read-only single-game inference for current Training Lab models."""
import json
import random
from pathlib import Path

from rl.dqn_config import DQN_ENCODER, dqn_options_from_saved
from rl.env import REWARD_VERSION
from rl.q_learning import QLearningAgent
from rl.state_encoder import ENCODER_VERSION, encode_state
from rl.training_lab_core import OUTPUT_ROOT, completed_lab_runs


def current_models(root=OUTPUT_ROOT):
    """List only completed runs with the current reward and encoder."""
    result = []
    for entry in completed_lab_runs(root=root, limit=1000):
        folder = entry['folder']
        try:
            summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
            algorithm = summary['algorithm']
            encoder = DQN_ENCODER if algorithm == 'deep_q_network' else ENCODER_VERSION
            variant = 'DQN' if algorithm == 'deep_q_network' else 'Q'
            if (summary.get('encoder') != encoder or
                    summary.get('runtime', {}).get('reward_version') != REWARD_VERSION or
                    summary.get('variants') != [variant]):
                continue
            model = folder / (f'model_{variant}.pt' if variant == 'DQN' else f'model_{variant}.json')
            if model.is_symlink() or not model.is_file() or model.resolve().parent != folder.resolve():
                continue
            result.append((folder, summary, model))
        except (KeyError, OSError, TypeError, ValueError):
            continue
    return result


class SingleAI:
    def __init__(self, folder, summary, model):
        folder, model = Path(folder), Path(model)
        if folder.is_symlink() or model.is_symlink() or model.resolve().parent != folder.resolve():
            raise ValueError('Unsafe model location')
        self.summary = summary
        self.name = summary['lab_config']['model_name']
        self.algorithm = summary['algorithm']
        self.variant = 'DQN' if self.algorithm == 'deep_q_network' else 'Q'
        expected = DQN_ENCODER if self.variant == 'DQN' else ENCODER_VERSION
        if (summary.get('encoder') != expected or summary.get('variants') != [self.variant] or
                summary.get('runtime', {}).get('reward_version') != REWARD_VERSION):
            raise ValueError('Incompatible model: current encoder and R3 reward required')
        if self.variant == 'DQN':
            from rl.dqn import DQNAgent
            options = dqn_options_from_saved(summary['training_config'])
            self.agent = DQNAgent.load(model, hidden_size=options.dqn_hidden_size,
                                       device='cpu', encoder=DQN_ENCODER)
        else:
            self.agent, config = QLearningAgent.load(model)
            if self.agent.encoder_version != ENCODER_VERSION or config.get('policy_variant') != 'Q':
                raise ValueError('Incompatible Q-Learning model')
        if self.agent.gamma != summary['training_config']['gamma'] or self.agent.gamma != summary['runtime'].get('reward_gamma'):
            raise ValueError('Model reward gamma does not match summary')
        self.rng = random.Random()

    def action(self, game):
        obs = game.observation()
        if self.variant == 'DQN':
            return self.agent.action(obs, epsilon=0.0, rng=self.rng)
        return self.agent.choose_action(encode_state(obs), epsilon=0.0,
                                        rng=self.rng, allowed_actions=game.legal_actions())

    def details(self):
        config = self.summary['training_config']
        return dict(algorithm=self.algorithm, reward=REWARD_VERSION,
                    hyperparameters=config, episodes=config['episodes'],
                    timesteps=self.summary.get('train_results', {}).get(self.variant, {}).get('mean_steps', 0),
                    model_name=self.name)
