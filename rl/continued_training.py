"""Safe warm-start from an immutable, completed Training Lab run.

This is NOT checkpoint/resume: only the Q-table or DQN network weights are
carried forward. Optimizer, replay buffer and RNG snapshots aren't serialized
by a finished DQN exchange model and are not reconstructed here.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .env import reward_for_saved_run, REWARD_VERSION
from .limits import MAX_Q_MODEL_BYTES
from .state_encoder import ENCODER_VERSION
from .dqn_config import DQN_ENCODER
from .training_lab_core import OUTPUT_ROOT
from piece_randomizer import version_for_saved_run

_RUN = re.compile(r'lab_[A-Za-z0-9_]{1,100}\Z')


@dataclass(frozen=True)
class ParentModel:
    folder: Path
    model_file: Path
    summary: dict
    variant: str
    prior_episodes: int
    model_sha256: str
    reward: object
    piece_randomizer: str

    def lineage(self, added: int) -> dict:
        return {
            'kind': 'warm_start',
            'parent_run_id': self.folder.name,
            'parent_variant': self.variant,
            'parent_model_sha256': self.model_sha256,
            'prior_episodes': self.prior_episodes,
            'added_episodes': added,
            'total_episodes': self.prior_episodes + added,
            'note': 'Fresh training RNG; DQN optimizer and replay are reset, not resumed',
        }


def load_parent(run_id: str, variant: str, algorithm: str,
                model_name: str, *, root: Path = OUTPUT_ROOT) -> ParentModel:
    if type(run_id) is not str or not _RUN.fullmatch(run_id):
        raise ValueError('Invalid parent run identifier')
    if variant not in (('DQN',) if algorithm == 'dqn' else ('Q',)):
        raise ValueError('Parent variant does not match selected algorithm')
    root = Path(root)
    folder = root / run_id
    if (folder.is_symlink() or not folder.is_dir()
            or folder.resolve().parent != root.resolve()):
        raise ValueError('Parent model must be a completed Training Lab result')
    summary_path = folder / 'summary.json'
    manifest_path = folder / 'manifest.json'
    if (summary_path.is_symlink() or manifest_path.is_symlink()
            or not summary_path.is_file() or summary_path.stat().st_size > 256_000
            or not manifest_path.is_file() or manifest_path.stat().st_size > 256_000):
        raise ValueError('Missing or unsafe parent metadata')
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (not isinstance(summary, dict)
            or summary.get('interface') != 'in_game_training_lab_v1'
            or summary.get('algorithm') != ('deep_q_network' if algorithm == 'dqn'
                                             else 'tabular_q_learning')
            or summary.get('lab_config', {}).get('model_name') != model_name
            or summary.get('variants') != [variant]
            or summary.get('encoder') != (DQN_ENCODER if algorithm == 'dqn' else ENCODER_VERSION)
            or summary.get('runtime', {}).get('reward_version') != REWARD_VERSION
            or manifest.get('schema') != 'ai-tetris-lab-results-v1'):
        raise ValueError('Parent model metadata incompatible with continuation')
    prior = (summary.get('continuation') or {}).get('total_episodes',
              (summary.get('training_config') or {}).get('episodes'))
    if type(prior) is not int or not 1 <= prior <= 100_000_000:
        raise ValueError('Parent episode count invalid')
    filename = f'model_{variant}.pt' if algorithm == 'dqn' else f'model_{variant}.json'
    model_file = folder / filename
    if (model_file.is_symlink() or not model_file.is_file()
            or model_file.resolve().parent != folder.resolve()
            or model_file.stat().st_size > (8*1024*1024 if algorithm == 'dqn' else MAX_Q_MODEL_BYTES)):
        raise ValueError('Missing or unsafe parent model file')
    with model_file.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    expected = manifest.get('sha256', {}).get(filename)
    if type(expected) is not str or digest != expected:
        raise ValueError('Parent model checksum does not match manifest')
    if summary['runtime'].get('reward_gamma') != summary['training_config'].get('gamma'):
        raise ValueError('Parent reward gamma does not match training config')
    reward = reward_for_saved_run(summary)
    randomizer = version_for_saved_run(summary)
    return ParentModel(folder, model_file, summary, variant, prior,
                       digest, reward, randomizer)
