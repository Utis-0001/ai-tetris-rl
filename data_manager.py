"""Conservative local-save management for AI Tetris.

No network access or file deletion. Normal saves are written atomically. An
existing save is snapshotted at most once per BACKUP_INTERVAL seconds, to limit
backup growth while retaining a recent recovery point. Exports preserve the
legacy language.json if present, but the game no longer reads or writes it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile

# Recognize legacy language.json for auditing and compatible backup exports only.
SAVE_NAMES = ('settings.json', 'language.json', 'leaderboard.json')
BACKUP_INTERVAL = 300  # 5 minutes: do not create a new backup on every key edit
WARN_DATA_BYTES = 50 * 1024 * 1024
WARN_FILE_BYTES = 1 * 1024 * 1024
WARN_BACKUPS = 40
WARN_EXPORTS = 10
MAX_SAVE_BYTES = {'settings.json': 64 * 1024, "language.json": 4 * 1024, "leaderboard.json": 2 * 1024 * 1024}


def _timestamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_bytes(path: Path, blob: bytes) -> None:
    """Write a temporary file in the same directory and atomically replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmpname = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmpname, path)
    finally:
        if os.path.exists(tmpname):
            os.unlink(tmpname)


def _snapshot(path: Path, previous: bytes, root: Path) -> Path | None:
    """Back up the previous bytes before an overwrite, throttled per-save-file."""
    folder = root / 'backups' / path.stem
    existing = sorted(folder.glob('*.json')) if folder.is_dir() else []
    if existing:
        recent = existing[-1]
        # Avoid duplicate snapshots; at most one snapshot per 5 minute interval.
        if recent.read_bytes() == previous:
            return None
        if (datetime.now(timezone.utc).timestamp() - recent.stat().st_mtime) < BACKUP_INTERVAL:
            return None
    dest = folder / f'{_timestamp()}_{_sha(previous)[:12]}.json'
    _atomic_bytes(dest, previous)
    return dest


def safe_write_json(path: Path, value, root: Path | None = None) -> bool:
    """Validate serializability, snapshot previous data, then replace atomically.

    Returns False if no bytes changed. If backup creation fails, the live save
    is left untouched and the error propagates to the game UI.
    """
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Refusing to overwrite a linked save file')
    root = Path(root) if root is not None else path.parent
    if path.name not in SAVE_NAMES or path.parent.resolve() != root.resolve():
        raise ValueError('Save location must be a known JSON file in data/')
    blob = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    if len(blob) > MAX_SAVE_BYTES[path.name]:
        raise ValueError(f'{path.name} exceeds the safe size limit; store large experiment data separately')
    if path.exists():
        previous = path.read_bytes()
        if len(previous) > 50 * 1024 * 1024:
            raise ValueError('Existing save exceeds backup safety limit; inspect manually')
        if previous == blob:
            return False
        _snapshot(path, previous, root)
    _atomic_bytes(path, blob)
    return True


def _walk_files(folder: Path):
    if not folder.exists():
        return
    for base, subdirs, files in os.walk(folder, followlinks=False):
        subdirs[:] = [d for d in subdirs if not (Path(base) / d).is_symlink()]
        for filename in files:
            file = Path(base) / filename
            if file.is_file() and not file.is_symlink():
                yield file


def _bytes_fmt(size):
    for unit in ('B', 'KiB', 'MiB', 'GiB'):
        if size < 1024 or unit == 'GiB':
            return f'{size:.1f} {unit}' if unit != 'B' else f'{size} B'
        size /= 1024


def audit_data(root: Path) -> dict:
    """Read-only inventory; returns relative names so paths aren't destructive."""
    root = Path(root)
    active = []
    for name in SAVE_NAMES:
        file = root / name
        active.append({'name': name, 'exists': file.is_file(), 'bytes': file.stat().st_size if file.is_file() else 0})
    files = list(_walk_files(root))
    backups = list(_walk_files(root / 'backups'))
    exports = list(_walk_files(root / 'exports'))
    total = sum(f.stat().st_size for f in files)
    backup_bytes = sum(f.stat().st_size for f in backups)
    export_bytes = sum(f.stat().st_size for f in exports)
    warnings = []
    if total > WARN_DATA_BYTES: warnings.append('data/ exceeds 50 MiB; review archive candidates')
    if len(backups) > WARN_BACKUPS: warnings.append('More than 40 backup files; inspect old snapshots')
    if len(exports) > WARN_EXPORTS: warnings.append('More than 10 exports; inspect old exports')
    for entry in active:
        if entry['bytes'] > WARN_FILE_BYTES:
            warnings.append(f"{entry['name']} exceeds 1 MiB; inspect save data")
        if entry['exists']:
            file = root / entry['name']
            try:
                if entry['bytes'] > MAX_SAVE_BYTES[entry['name']]:
                    raise ValueError('size limit exceeded')
                _validate_live(entry['name'], json.loads(file.read_bytes()))
                entry['valid'] = True
            except (ValueError, TypeError, UnicodeError, OSError) as error:
                entry['valid'] = False
                warnings.append(f"{entry['name']} validation failed: {error}")
    return {'root': str(root), 'bytes': total, 'bytes_text': _bytes_fmt(total),
            'file_count': len(files), 'backup_count': len(backups),
            'backup_bytes': backup_bytes, 'export_count': len(exports),
            'export_bytes': export_bytes, 'active': active, 'warnings': warnings}


def _validate_live(name, value):
    """Keep exports compatible with Store's save-format validation."""
    from storage import normalize_controls
    if name == 'settings.json':
        normalize_controls(value)
    elif name == 'language.json':
        # V0.3.x saved en/zh-TW; preserve validation for historical archives.
        if not isinstance(value, dict) or value.get('language') not in ('en', 'zh-TW'):
            raise ValueError('Invalid language save')
    elif name == 'leaderboard.json':
        if not isinstance(value, list) or len(value) > 10:
            raise ValueError('Invalid leaderboard length')
        for row in value:
            if not isinstance(row, dict) or type(row.get('score')) is not int or row['score'] < 0 or not isinstance(row.get('name'), str) or row.get('type') not in ('human', 'ai'):
                raise ValueError('Invalid leaderboard record')
    else:
        raise ValueError('Unknown save file')


def export_data(root: Path) -> Path:
    """Export current saves and their hashes as a verified ZIP; never overwrite."""
    root = Path(root)
    payload = {}
    for name in SAVE_NAMES:
        file = root / name
        if file.is_file():
            blob = file.read_bytes()
            value = json.loads(blob)
            _validate_live(name, value)
            payload[name] = blob
    if not payload:
        raise ValueError('There are no saved settings or scores to export')
    target_dir = root / 'exports'
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'format': 'AI-Tetris-data-export-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'files': {name: {'size': len(blob), 'sha256': _sha(blob)} for name, blob in payload.items()}}
    fd, temp = tempfile.mkstemp(prefix='.export.', suffix='.tmp', dir=target_dir)
    os.close(fd)
    try:
        with ZipFile(temp, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr('manifest.json', json.dumps(manifest, indent=2, ensure_ascii=False))
            for name, blob in payload.items():
                archive.writestr('files/' + name, blob)
        # Timestamp plus random suffix: previous exports are never replaced.
        suffix = Path(temp).stem.split('.')[-1]
        dest = target_dir / f'tetris_data_{_timestamp()}_{suffix}.zip'
        os.replace(temp, dest)
        return dest
    finally:
        if os.path.exists(temp): os.unlink(temp)


def verify_export(archive_path: Path) -> dict:
    """Read-only verification of CRC, manifest checksums, and expected save schemas."""
    with ZipFile(archive_path, 'r') as archive:
        names = archive.namelist()
        if 'manifest.json' not in names or len(names) != len(set(names)):
            raise ValueError('Invalid export manifest or duplicate archive entries')
        manifest = json.loads(archive.read('manifest.json'))
        if manifest.get('format') != 'AI-Tetris-data-export-v1':
            raise ValueError('Unsupported export format')
        content = manifest.get('files')
        if not isinstance(content, dict) or not content or not set(content).issubset(SAVE_NAMES):
            raise ValueError('Unexpected export file list')
        if set(names) != {'manifest.json'} | {'files/' + n for n in content}:
            raise ValueError('Archive contains extra or missing files')
        for name, desc in content.items():
            path = 'files/' + name
            info = archive.getinfo(path)
            if info.file_size > 2 * 1024 * 1024:
                raise ValueError(f'Export entry too large: {name}')
            blob = archive.read(path)
            if desc.get('size') != len(blob) or desc.get('sha256') != _sha(blob):
                raise ValueError(f'Integrity verification failed: {name}')
            _validate_live(name, json.loads(blob))
        return manifest


def preview_cleanup(root: Path, *, keep_backups=20, keep_exports=5) -> list[dict]:
    """List older files for HUMAN review; deliberately never deletes anything."""
    root = Path(root)
    candidates = []
    b_root = root / 'backups'
    if b_root.exists():
        for directory in b_root.iterdir():
            if directory.is_dir() and not directory.is_symlink():
                entries = sorted(_walk_files(directory), key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
                for f in entries[keep_backups:]:
                    candidates.append({'file': f.relative_to(root).as_posix(), 'bytes': f.stat().st_size, 'reason': 'older backup snapshot'})
    exports = sorted(_walk_files(root / 'exports'), key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    for f in exports[keep_exports:]:
        candidates.append({'file': f.relative_to(root).as_posix(), 'bytes': f.stat().st_size, 'reason': 'older export; verify independent backup first'})
    return candidates


def main():
    parser = argparse.ArgumentParser(description='Local data management (no deletion or networking).')
    parser.add_argument('command', choices=('audit', 'export', 'verify', 'preview-cleanup'))
    parser.add_argument('archive', nargs='?', help='ZIP path for verify')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent / 'data')
    args = parser.parse_args()
    try:
        if args.command == 'audit':
            print(json.dumps(audit_data(args.root), ensure_ascii=False, indent=2))
        elif args.command == 'export':
            path = export_data(args.root)
            print('Export created:', path)
            print('Verified files:', ', '.join(verify_export(path)['files']))
        elif args.command == 'verify':
            if not args.archive: parser.error('verify needs a ZIP path')
            manifest = verify_export(Path(args.archive))
            print('Integrity OK:', ', '.join(manifest['files']))
        else:
            rows = preview_cleanup(args.root)
            if not rows: print('No candidates. No files changed.')
            for row in rows: print(f"{_bytes_fmt(row['bytes']):>10}  {row['file']}  ({row['reason']})")
            print('PREVIEW ONLY: no files were modified or deleted.')
    except (OSError, ValueError, json.JSONDecodeError, BadZipFile) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
