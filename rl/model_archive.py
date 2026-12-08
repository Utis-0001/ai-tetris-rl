"""Reversible in-game model removal without deleting training evidence.

Only completed Training Lab runs directly inside training_outputs can be moved
into training_outputs/.model_archive. No recursive deletion is performed.
Previously exported ZIPs, imported source ZIPs, data/ and research baselines
remain untouched. The archive is intentionally excluded from the model list.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from .training_lab_core import OUTPUT_ROOT, completed_lab_runs

ARCHIVE_NAME = '.model_archive'


def _root(root: Path) -> Path:
    root = Path(root)
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError('Invalid training output directory')
    return root


def _check_managed(folder: Path, root: Path) -> Path:
    folder = Path(folder)
    root = _root(root)
    if (folder.is_symlink() or not folder.is_dir() or folder.parent.resolve() != root.resolve()
            or not folder.name.startswith('lab_') or folder.name.startswith('lab_.')):
        raise ValueError('Only completed Training Lab models can be removed')
    if folder not in (run['folder'] for run in completed_lab_runs(root, limit=1000)):
        raise ValueError('This model is not a completed Training Lab result')
    # A directory move must never carry links to data outside its own result tree.
    for item in folder.rglob('*'):
        if item.is_symlink():
            raise ValueError('Refusing to archive a model containing symbolic links')
    return folder


def archive_model(folder: Path, *, root: Path = OUTPUT_ROOT) -> Path:
    """Move one finished model to a private archive; never permanently delete it."""
    root = _root(root)
    folder = _check_managed(folder, root)
    archive_root = root / ARCHIVE_NAME
    if archive_root.is_symlink() or (archive_root.exists() and not archive_root.is_dir()):
        raise ValueError('Unsafe archive directory')
    archive_root.mkdir(parents=True, exist_ok=True)
    # A random suffix prevents collisions between repeated archival attempts.
    destination = archive_root / f'{folder.name}_{uuid.uuid4().hex[:12]}'
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Archive name collision')
    # Same-filesystem rename, never recursive remove, never overwrites destination.
    folder.rename(destination)
    return destination


def archived_models(*, root: Path = OUTPUT_ROOT, limit: int = 500) -> list[dict]:
    root = _root(root)
    archive_root = root / ARCHIVE_NAME
    if archive_root.is_symlink() or not archive_root.is_dir():
        return []
    result = []
    for folder in sorted(archive_root.iterdir(), reverse=True):
        if len(result) >= limit:
            break
        if folder.is_symlink() or not folder.is_dir():
            continue
        summary_path = folder / 'summary.json'
        try:
            if summary_path.is_symlink() or summary_path.stat().st_size > 256_000:
                continue
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
            if summary.get('interface') != 'in_game_training_lab_v1':
                continue
            lab = summary.get('lab_config', {})
            name = lab.get('model_name', 'Model')
            if not isinstance(name, str) or len(name) > 40:
                continue
            algo = lab.get('algorithm', 'q_learning')
            if algo not in ('q_learning','dqn'):
                continue
            result.append({'folder': folder, 'model_name': name, 'algorithm': algo})
        except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
            continue
    return result


def restore_model(folder: Path, *, root: Path = OUTPUT_ROOT) -> Path:
    """Return a previously archived model to the active library under a NEW id."""
    root = _root(root)
    archive_root = root / ARCHIVE_NAME
    folder = Path(folder)
    if (archive_root.is_symlink() or folder.is_symlink() or not folder.is_dir()
            or folder.parent.resolve() != archive_root.resolve()
            or folder not in (item['folder'] for item in archived_models(root=root))):
        raise ValueError('Only archived Training Lab models can be restored')
    for item in folder.rglob('*'):
        if item.is_symlink():
            raise ValueError('Cannot restore a model containing symbolic links')
    dest = root / f"lab_restored_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError('Restore name collision')
    folder.rename(dest)
    return dest
