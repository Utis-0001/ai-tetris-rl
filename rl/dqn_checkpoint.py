"""Local, episode-boundary DQN checkpoints (never accepted via teammate ZIPs).

Two alternating slots preserve the previous valid snapshot during a new write.
Model exchange stays weights-only; this private checkpoint includes optimizer,
RNG and replay required to resume learning faithfully.
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

SCHEMA = 'ai-tetris-dqn-local-checkpoint-v3-r3'
MAX_STATE_BYTES = 32 * 1024 * 1024
MAX_REPLAY_BYTES = 256 * 1024 * 1024
MAX_META_BYTES = 8 * 1024 * 1024


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _check_regular(path: Path, maximum: int):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= maximum:
        raise ValueError(f'Invalid checkpoint file: {path.name}')


def _read_slot(folder: Path, slot: int, *, settings=None):
    meta_path = folder / f'slot{slot}.json'
    _check_regular(meta_path, MAX_META_BYTES)
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if (not isinstance(meta, dict) or meta.get('schema') != SCHEMA or meta.get('slot') != slot
            or type(meta.get('episode')) is not int or meta['episode'] < 1):
        raise ValueError('Invalid DQN checkpoint metadata')
    if settings is not None and meta.get('settings') != asdict(settings):
        raise ValueError('Checkpoint hyperparameters do not match this training run')
    if (not isinstance(meta.get('train_rows'), list)
            or len(meta['train_rows']) != meta['episode']
            or any(not isinstance(row, dict) for row in meta['train_rows'])):
        raise ValueError('Incomplete checkpoint training records')
    for suffix, maximum in (('state.pt', MAX_STATE_BYTES), ('replay.npz', MAX_REPLAY_BYTES)):
        name = f'slot{slot}.{suffix}'
        path = folder / name
        _check_regular(path, maximum)
        if _digest(path) != meta.get('sha256', {}).get(name):
            raise ValueError('Checkpoint SHA-256 mismatch')
    return meta


def latest_checkpoint(stage: Path, *, settings=None):
    """Select newest complete, hash-verified slot; ignore interrupted writes."""
    stage = Path(stage)
    if stage.is_symlink() or not stage.is_dir():
        return None
    folder = stage / '.checkpoints'
    if folder.is_symlink() or not folder.is_dir():
        return None
    valid = []
    for slot in (0,1):
        try:
            meta = _read_slot(folder, slot, settings=settings)
            valid.append(meta)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue
    return max(valid, key=lambda row: row['episode']) if valid else None


def save_checkpoint(stage: Path, agent, settings, train_rows: list[dict], *, previous_slot=None):
    """Commit a checkpoint at an episode boundary, with atomic metadata last."""
    import numpy as np
    import torch

    stage = Path(stage)
    if stage.is_symlink() or not stage.is_dir() or not stage.name.startswith('.pending_lab_'):
        raise ValueError('Checkpoint must stay inside a pending Training Lab run')
    if not train_rows or len(train_rows) > settings.episodes:
        raise ValueError('Invalid checkpoint episode count')
    folder = stage / '.checkpoints'
    if folder.is_symlink():
        raise ValueError('Linked checkpoint folder not allowed')
    folder.mkdir(exist_ok=True)
    if previous_slot not in (None, 0, 1):
        raise ValueError('Invalid previous checkpoint slot')
    slot = 0 if previous_slot is None else 1 - previous_slot
    unique = uuid4().hex
    state_tmp = folder / f'.state_{unique}.tmp'
    replay_tmp = folder / f'.replay_{unique}.tmp'
    meta_tmp = folder / f'.meta_{unique}.tmp'
    state_dst = folder / f'slot{slot}.state.pt'
    replay_dst = folder / f'slot{slot}.replay.npz'
    meta_dst = folder / f'slot{slot}.json'
    try:
        payload = dict(online=agent.online.state_dict(), target=agent.target.state_dict(),
                       optimizer=agent.optimizer.state_dict(),rng=agent.rng.getstate(),
                       steps=agent.steps,updates=agent.updates,
                       torch_rng=torch.get_rng_state())
        if torch.cuda.is_available() and agent.device == 'cuda':
            payload['cuda_rng'] = torch.cuda.get_rng_state_all()
        with state_tmp.open('xb') as stream:
            torch.save(payload, stream)
        with replay_tmp.open('xb') as stream:
            np.savez_compressed(stream, **agent.replay.export_arrays())
        _check_regular(state_tmp, MAX_STATE_BYTES)
        _check_regular(replay_tmp, MAX_REPLAY_BYTES)
        meta=dict(schema=SCHEMA,slot=slot,episode=len(train_rows),
                  settings=asdict(settings),train_rows=train_rows,
                  sha256={state_dst.name:_digest(state_tmp),
                          replay_dst.name:_digest(replay_tmp)})
        encoded=(json.dumps(meta,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode('utf-8')
        if len(encoded)>MAX_META_BYTES:
            raise ValueError('Checkpoint metadata too large')
        with meta_tmp.open('xb') as stream:
            stream.write(encoded)
        # The metadata is the commit marker. Existing valid slot remains intact
        # until new state and replay have both been fully written.
        os.replace(state_tmp, state_dst)
        os.replace(replay_tmp, replay_dst)
        os.replace(meta_tmp, meta_dst)
    finally:
        for path in (state_tmp,replay_tmp,meta_tmp):
            if path.exists():
                path.unlink()  # only temporary files created by this call
    return slot


def restore_checkpoint(stage: Path, agent, settings):
    """Restore local checkpoint to a newly constructed agent. Return rows/slot."""
    import numpy as np
    import torch

    stage = Path(stage)
    meta = latest_checkpoint(stage, settings=settings)
    if meta is None:
        raise ValueError('No complete checkpoint for this training configuration')
    folder = stage / '.checkpoints'
    slot = meta['slot']
    state_path=folder / f'slot{slot}.state.pt'
    replay_path=folder / f'slot{slot}.replay.npz'
    payload=torch.load(state_path,map_location='cpu',weights_only=True)
    required={'online','target','optimizer','rng','steps','updates','torch_rng'}
    if not isinstance(payload,dict) or not required.issubset(payload):
        raise ValueError('Incomplete DQN training state')
    if type(payload['steps']) is not int or type(payload['updates']) is not int:
        raise ValueError('Invalid DQN training counters')
    for key, network in (('online',agent.online),('target',agent.target)):
        target=network.state_dict()
        state=payload[key]
        if not isinstance(state,dict) or set(state)!=set(target):
            raise ValueError('Checkpoint network architecture mismatch')
        for name,tensor in state.items():
            if (not isinstance(tensor,torch.Tensor) or tensor.shape!=target[name].shape
                    or tensor.dtype!=target[name].dtype or not bool(torch.isfinite(tensor).all())):
                raise ValueError('Checkpoint contains invalid network weights')
    # Check replay before mutating the agent.
    with zipfile.ZipFile(replay_path) as zf:
        expected={'states.npy','next_states.npy','actions.npy','rewards.npy','terminated.npy','truncated.npy'}
        if set(zf.namelist())!=expected:
            raise ValueError('Unexpected checkpoint replay contents')
        maximum=settings.dqn_buffer_size * (agent.input_size*4*2 + 32) + 4096
        if sum(info.file_size for info in zf.infolist()) > maximum:
            raise ValueError('Checkpoint replay exceeds capacity')
    with np.load(replay_path,allow_pickle=False) as raw:
        arrays={name:raw[name] for name in raw.files}
    agent.replay.import_arrays(arrays)
    agent.online.load_state_dict(payload['online'],strict=True)
    agent.target.load_state_dict(payload['target'],strict=True)
    agent.optimizer.load_state_dict(payload['optimizer'])
    agent.rng.setstate(payload['rng'])
    agent.steps=payload['steps']
    agent.updates=payload['updates']
    if agent.steps < len(agent.replay) or agent.updates < 0:
        raise ValueError('Inconsistent checkpoint counters')
    torch.set_rng_state(payload['torch_rng'])
    if agent.device=='cuda':
        cuda_state=payload.get('cuda_rng')
        if cuda_state is None:
            raise ValueError('CUDA RNG unavailable in checkpoint')
        torch.cuda.set_rng_state_all(cuda_state)
    return meta['episode'],meta['train_rows'],slot
