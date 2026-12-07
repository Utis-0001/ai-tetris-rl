"""Common, no-overwrite Training Lab publication for Q-Learning and DQN.

The exchange format remains ai-tetris-lab-results-v1. Training artifacts
folders are intentionally excluded; teammate ZIPs contain only the completed
model, summary and experiment CSVs.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path


def publish_run(stage: Path, final: Path, run_id: str) -> Path:
    stage, final = Path(stage), Path(final)
    if (stage.is_symlink() or not stage.is_dir() or final.exists()
            or stage.parent.resolve() != final.parent.resolve()
            or final.name != run_id or stage.name != f'.pending_{run_id}'
            or not run_id.startswith('lab_')
            or any(not(c.isalnum() or c == '_') for c in run_id)):
        raise ValueError('Unsafe Training Lab publication target')
    manifest_path = stage / 'manifest.json'
    zipped = stage / f'{run_id}.zip'
    if manifest_path.exists() or zipped.exists():
        raise FileExistsError('Training Lab publication files already exist')
    payload = sorted(p for p in stage.iterdir() if p.is_file())
    if any(p.is_symlink() for p in payload):
        raise ValueError('Linked output files are not supported')
    if not any(p.name == 'summary.json' for p in payload):
        raise ValueError('Training Lab summary missing')
    digest = {}
    for p in payload:
        h = hashlib.sha256()
        with p.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                h.update(block)
        digest[p.name] = h.hexdigest()
    with manifest_path.open('x', encoding='utf-8') as stream:
        json.dump({'schema':'ai-tetris-lab-results-v1','sha256':digest},
                  stream,indent=2)
        stream.write('\n')
    with zipfile.ZipFile(zipped,mode='x',compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as archive:
        for p in sorted(stage.iterdir()):
            if p.is_file() and p != zipped and not p.is_symlink():
                archive.write(p,arcname=p.name)
    # No rename if destination exists; never replace an older run.
    if final.exists():
        raise FileExistsError('Finished Training Lab run already exists')
    stage.rename(final)
    return final
