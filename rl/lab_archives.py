"""Safe, non-destructive exchange of Training Lab ZIPs (no pygame dependency).

Only the application's own v1 Q-Learning or v1 DQN result format is accepted.  Archives
are treated as untrusted data: no extractall, path traversal, executable file,
pickle, arbitrary nested folder, or unbounded decompression is permitted.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import stat
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

from .q_learning import MAX_MODEL_BYTES, QLearningAgent
from .limits import MAX_ARCHIVE_BYTES, MAX_TOTAL_UNPACKED, MAX_TRAIN_CSV_BYTES, MIB
from .state_encoder import ENCODER_VERSION
from .training_lab_core import OUTPUT_ROOT, ROOT, validate_model_name

EXPORT_ROOT = ROOT / 'training_exports'
IMPORT_INBOX = ROOT / 'training_imports'
MAX_ARCHIVE_FILES = 16
MAX_CSV_BYTES = MAX_TRAIN_CSV_BYTES
SMALL_BYTES = 256 * 1024
KNOWN_POLICIES = ('Q',)
_ALLOWED_NAME = re.compile(r'(?:model_Q\.json|model_DQN\.pt|train_episodes_(?:Q|DQN)\.csv|evaluation_episodes\.csv|action_counts\.csv|summary\.json|manifest\.json)\Z')
_SHA = re.compile(r'[0-9a-f]{64}\Z')


def _file_digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _unique_run_id() -> str:
    return f"lab_import_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def _bounded_read(stream, maximum: int) -> bytes:
    result = stream.read(maximum + 1)
    if len(result) > maximum:
        raise ValueError('ZIP member exceeds safety limit')
    return result


def read_verified_archive(source: str | Path) -> tuple[dict[str, bytes], dict]:
    """Read verified original-format ZIP; never write or execute its contents."""
    source = Path(source)
    if source.is_symlink() or not source.is_file() or source.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError(f'Select a regular Training Lab ZIP of at most {MAX_ARCHIVE_BYTES // MIB} MiB')
    try:
        with zipfile.ZipFile(source, 'r') as archive:
            infos = archive.infolist()
            if not 4 <= len(infos) <= MAX_ARCHIVE_FILES:
                raise ValueError('Unexpected number of Training Lab files')
            names = [item.filename for item in infos]
            if len(names) != len(set(names)) or any(not _ALLOWED_NAME.fullmatch(name) for name in names):
                raise ValueError('Unsafe or unexpected ZIP entry (use the auto-exported ZIP)')
            if sum(item.file_size for item in infos) > MAX_TOTAL_UNPACKED:
                raise ValueError('ZIP contents exceed size limit')
            for item in infos:
                mode = item.external_attr >> 16
                if stat.S_IFMT(mode) == stat.S_IFLNK or item.is_dir() or item.flag_bits & 0x1:
                    raise ValueError('ZIP links, folders and encrypted files are not supported')
                cap = ((8*1024*1024) if item.filename.endswith('.pt') else MAX_MODEL_BYTES if item.filename.startswith('model_')
                       else MAX_CSV_BYTES if item.filename.endswith('.csv') else SMALL_BYTES)
                if item.file_size > cap:
                    raise ValueError(f'ZIP entry too large: {item.filename}')
            payload: dict[str, bytes] = {}
            for item in infos:
                cap = ((8*1024*1024) if item.filename.endswith('.pt') else MAX_MODEL_BYTES if item.filename.startswith('model_')
                       else MAX_CSV_BYTES if item.filename.endswith('.csv') else SMALL_BYTES)
                with archive.open(item) as stream:
                    payload[item.filename] = _bounded_read(stream, cap)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, RuntimeError) as exc:
        raise ValueError(f'Invalid Training Lab ZIP: {exc}') from exc
    try:
        manifest = json.loads(payload['manifest.json'])
        summary = json.loads(payload['summary.json'])
    except (KeyError, UnicodeError, ValueError, TypeError) as exc:
        raise ValueError('Missing or invalid Training Lab manifest/summary') from exc
    if not isinstance(manifest, dict) or manifest.get('schema') != 'ai-tetris-lab-results-v1':
        raise ValueError('Incompatible Training Lab manifest schema')
    hashes = manifest.get('sha256')
    if not isinstance(hashes, dict) or set(hashes) != set(payload) - {'manifest.json'}:
        raise ValueError('Training Lab manifest does not match ZIP contents')
    for name, expected in hashes.items():
        if not isinstance(expected, str) or not _SHA.fullmatch(expected):
            raise ValueError('Invalid SHA-256 value in manifest')
        if hashlib.sha256(payload[name]).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {name}')
    if not isinstance(summary, dict) or summary.get('interface') != 'in_game_training_lab_v1':
        raise ValueError('Not a supported Training Lab result')
    is_dqn = summary.get('algorithm') == 'deep_q_network'
    if is_dqn:
        from .dqn_config import DQN_ENCODER
        if summary.get('encoder') != DQN_ENCODER:
            raise ValueError('Unsupported DQN state encoder')
    elif summary.get('algorithm') != 'tabular_q_learning' or summary.get('encoder') != ENCODER_VERSION:
        raise ValueError('Unsupported algorithm or state encoder')
    from .env import REWARD_VERSION
    if summary.get('runtime', {}).get('reward_version') != REWARD_VERSION:
        raise ValueError('Incompatible reward version: R4 required')
    training = summary.get('training_config')
    gamma = summary.get('runtime', {}).get('reward_gamma')
    if (not isinstance(training, dict) or type(gamma) not in (int,float)
            or not 0 <= gamma <= 1 or gamma != training.get('gamma')):
        raise ValueError('Invalid or inconsistent reward gamma metadata')
    config = summary.get('lab_config')
    if not isinstance(config, dict) or config.get('algorithm') != ('dqn' if is_dqn else 'q_learning'):
        raise ValueError('Invalid lab configuration')
    validate_model_name(config.get('model_name'))
    variants = summary.get('variants')
    allowed = ('DQN',) if is_dqn else KNOWN_POLICIES
    if (not isinstance(variants, list) or len(variants) != 1
            or any(type(v) is not str or v not in allowed for v in variants)
            or len(set(variants)) != len(variants)):
        raise ValueError('Invalid policy list in result')
    required = {'manifest.json', 'summary.json', 'evaluation_episodes.csv', 'action_counts.csv'}
    for variant in variants:
        required.update(((f'model_{variant}.pt' if is_dqn else f'model_{variant}.json'),
                         f'train_episodes_{variant}.csv'))
    if set(payload) != required:
        raise ValueError('Missing or unexpected Training Lab result files')
    if not isinstance(summary.get('training_config'), dict):
        raise ValueError('Invalid training settings in summary')
    if not isinstance(summary.get('results'), dict) or set(summary['results']) != set(variants):
        raise ValueError('Evaluation summaries do not match model policies')
    for variant in variants:
        result = summary['results'][variant]
        if not isinstance(result, dict):
            raise ValueError('Invalid policy evaluation summary')
        for field in ('mean_score', 'mean_lines', 'mean_total_reward'):
            value = result.get(field)
            if type(value) not in (int, float) or not (-1e12 < value < 1e12):
                raise ValueError(f'Invalid evaluation metric {variant}.{field}')
    return payload, summary


def _verify_models(folder: Path, summary: dict) -> None:
    """Use the existing bounded JSON Q-Learning loader; never deserialize code."""
    if summary['algorithm'] == 'deep_q_network':
        from .dqn import DQNAgent
        from .dqn_config import dqn_options_from_saved
        options = dqn_options_from_saved(summary['training_config'])
        if (summary.get('model_format') != 'torch_versioned_state_dict_weights_only'
                or summary.get('neural_network', {}).get('hidden_size') != options.dqn_hidden_size):
            raise ValueError('Invalid DQN model metadata')
        agent = DQNAgent.load(folder / 'model_DQN.pt', hidden_size=options.dqn_hidden_size,device='cpu',encoder=summary['encoder'])
        if agent.gamma != options.gamma:
            raise ValueError('DQN gamma does not match summary')
        return
    for variant in summary['variants']:
        try:
            agent, config = QLearningAgent.load(folder / f'model_{variant}.json')
        except (OSError, ValueError, TypeError, KeyError, UnicodeError) as exc:
            raise ValueError(f'Incompatible Q-Learning model {variant}: {exc}') from exc
        if (agent.gamma != summary['training_config']['gamma']
                or agent.encoder_version != summary['encoder']
                or config.get('policy_variant') != variant
                or config.get('algorithm') != 'q_learning'
                or config.get('model_name') != summary['lab_config']['model_name']):
            raise ValueError(f'Model metadata does not match summary: {variant}')


def import_lab_zip(source: str | Path, *, root: Path = OUTPUT_ROOT) -> Path:
    """Validate and import into a NEW run directory without touching source or old runs."""
    source = Path(source)
    payload, summary = read_verified_archive(source)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(5):
        run_id = _unique_run_id()
        final = root / run_id
        stage = root / f'.pending_{run_id}'
        if not final.exists() and not stage.exists():
            break
    else:
        raise FileExistsError('Could not reserve a new unique imported-run name')
    stage.mkdir(exist_ok=False)
    try:
        for name, data in payload.items():
            with (stage / name).open('xb') as stream:
                stream.write(data)
        _verify_models(stage, summary)
        with (stage / f'{run_id}.zip').open('xb') as dest, source.open('rb') as src:
            shutil.copyfileobj(src, dest)
        (stage / 'import_receipt.json').write_text(
            json.dumps({'imported_at': datetime.now().isoformat(timespec='seconds'),
                        'source_filename': source.name,
                        'source_sha256': _file_digest(source)},
                       ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        stage.rename(final)
        return final
    except Exception:
        # Only undo the brand-new, uniquely named staging directory made above.
        shutil.rmtree(stage)
        raise


def export_lab_zip(folder: str | Path, *, root: Path = OUTPUT_ROOT,
                   export_root: Path = EXPORT_ROOT) -> Path:
    """Copy an intact, verified result ZIP to a new export folder without overwriting."""
    root = Path(root)
    folder = Path(folder)
    if (folder.is_symlink() or not folder.is_dir() or folder.resolve().parent != root.resolve()
            or not folder.name.startswith('lab_')):
        raise ValueError('Only completed local Training Lab results may be exported')
    archive = folder / (folder.name + '.zip')
    if archive.is_symlink():
        raise ValueError('Refusing a linked ZIP')
    _, summary = read_verified_archive(archive)
    if not all((folder / (f'model_{v}.pt' if v == 'DQN' else f'model_{v}.json')).is_file() for v in summary['variants']):
        raise ValueError('Saved model files are missing')
    export_root = Path(export_root)
    export_root.mkdir(parents=True, exist_ok=True)
    output = export_root / f'{folder.name}_export_{uuid.uuid4().hex[:8]}.zip'
    with output.open('xb') as dest, archive.open('rb') as src:
        shutil.copyfileobj(src, dest)
    return output
