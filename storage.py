"""Project-local settings and scores; no network access."""
import json
from data_manager import safe_write_json, audit_data, export_data
from pathlib import Path
from datetime import datetime, timezone
import math
from i18n import LANGUAGES, DEFAULT_LANGUAGE

import sys
ROOT = (Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent) / 'data'
ACTIONS = ('left','right','cw','ccw','down','drop','hold')
# Split-keyboard defaults to reduce hand overlap in local two-player games.
# Right-side player: arrow keys for horizontal movement, numeric keypad for
# the remaining five actions. SDL/Pygame names numpad keys as "[1]" ... "[5]".
# Left-side player: WASD + Q/E/F. Existing data/settings.json is NOT reset.
DEFAULTS = {'p1': dict(zip(ACTIONS, ('left','right','[4]','[5]','[1]','[2]','[3]'))),
            'p2': dict(zip(ACTIONS, ('a','d','w','q','s','f','e')))}
RESERVED = {'escape','return','enter','p','r','tab','backspace','delete','unknown'}
# Single-player and two-player key maps are independent from V0.3.0 onward.
# Preserve the familiar single-player V0.2.1 controls when there is no saved data.
SINGLE_DEFAULTS = dict(zip(ACTIONS, ('left','right','up','z','down','space','c')))
CONTROL_SCHEMA_VERSION = 2


def read(path, default):
    if not path.exists():
        return default
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def write(path, value):
    """Atomic, snapshot-protected save; never truncate an existing file in place."""
    return safe_write_json(Path(path), value)


def defaults():
    return {p: dict(b) for p,b in DEFAULTS.items()}


def control_defaults():
    return {'version': CONTROL_SCHEMA_VERSION,
            'single': dict(SINGLE_DEFAULTS), 'multi': defaults()}


def validate_single(bindings):
    if not isinstance(bindings, dict) or set(bindings) != set(ACTIONS):
        raise ValueError('Invalid single-player actions')
    keys = list(bindings.values())
    if any(not isinstance(key, str) or not key or key in RESERVED for key in keys):
        raise ValueError('Reserved or invalid single-player key')
    if len(set(keys)) != len(keys):
        raise ValueError('Single-player key already assigned')
    return bindings


def normalize_controls(value):
    """Read-only migration: old {p1,p2} maps become separate single + multi maps.

    Existing users retain their previous P1 keys in single player and both
    players' keys in multiplayer. The original JSON is not rewritten on load.
    """
    if not isinstance(value, dict):
        raise ValueError('Invalid controls structure')
    if set(value) == {'p1', 'p2'}:
        validate_bindings(value)
        return {'version': CONTROL_SCHEMA_VERSION, 'single': dict(value['p1']),
                'multi': {p: dict(value[p]) for p in DEFAULTS}}
    if set(value) != {'version', 'single', 'multi'} or type(value['version']) is not int or value['version'] != CONTROL_SCHEMA_VERSION:
        raise ValueError('Unsupported controls schema')
    validate_single(value['single'])
    validate_bindings(value['multi'])
    return {'version': CONTROL_SCHEMA_VERSION, 'single': dict(value['single']),
            'multi': {p: dict(value['multi'][p]) for p in DEFAULTS}}


def validate_bindings(bindings):
    if not isinstance(bindings, dict) or set(bindings) != set(DEFAULTS):
        raise ValueError('Invalid players')
    keys = []
    for p in DEFAULTS:
        if not isinstance(bindings[p], dict) or set(bindings[p]) != set(ACTIONS):
            raise ValueError('Invalid actions')
        for key in bindings[p].values():
            if not isinstance(key,str) or not key or key in RESERVED:
                raise ValueError('Reserved or invalid key')
            keys.append(key)
    if len(set(keys)) != len(keys):
        raise ValueError('Key already assigned')
    return bindings


def rank_key(row):
    return (-row['score'], -row.get('lines',0), row.get('date',''))


class Store:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.settings_path = self.root/'settings.json'
        self.scores_path = self.root/'leaderboard.json'
        self.language_path = self.root/'language.json'

    def data_report(self):
        return audit_data(self.root)

    def export_backup(self):
        return export_data(self.root)

    def controls(self):
        return normalize_controls(read(self.settings_path, control_defaults()))

    def save_controls(self, controls):
        # Validate the full structure before atomic replacement and recovery snapshot.
        normalized = normalize_controls(controls)
        write(self.settings_path, normalized)

    def settings(self):
        """Backward-compatible view for the V0.2.x two-player settings API."""
        return self.controls()['multi']

    def save_settings(self, bindings):
        """Legacy API: preserve single controls if modern data already exists."""
        validate_bindings(bindings)
        if self.settings_path.exists():
            raw = read(self.settings_path, {})
            if isinstance(raw, dict) and 'version' in raw:
                controls = normalize_controls(raw)
                controls['multi'] = {p: dict(b) for p, b in bindings.items()}
                return self.save_controls(controls)
        write(self.settings_path, bindings)

    def language(self):
        """Independent from legacy key bindings for V0.2.1 compatibility."""
        value = read(self.language_path, {'language': DEFAULT_LANGUAGE})
        if not isinstance(value, dict) or value.get('language') not in LANGUAGES:
            raise ValueError('Invalid language setting')
        return value['language']

    def save_language(self, language):
        if language not in LANGUAGES:
            raise ValueError('Unsupported language')
        write(self.language_path, {'language': language})

    def scores(self):
        rows = read(self.scores_path, [])
        if not isinstance(rows,list):
            raise ValueError('Invalid leaderboard file')
        for row in rows:
            if not isinstance(row,dict) or not isinstance(row.get('score'),int) or row['score'] < 0 or not isinstance(row.get('name'),str) or row.get('type') not in ('human','ai'):
                raise ValueError('Invalid leaderboard record')
        return sorted(rows, key=rank_key)[:10]

    def qualifies(self, score, lines=0):
        rows = self.scores()
        return len(rows)<10 or (score, lines) > (rows[-1]['score'], rows[-1].get('lines',0))

    def record(self, name, score, lines, pieces, *, kind='human', model=None, seconds=None):
        if kind not in ('human','ai') or not isinstance(name,str) or not name.strip():
            raise ValueError('Invalid player')
        if any(type(n) is not int or n<0 for n in (score,lines,pieces)):
            raise ValueError('Invalid result')
        if kind=='ai':
            required={'algorithm','reward','hyperparameters','episodes','timesteps'}
            if not isinstance(model,dict) or not required.issubset(model):
                raise ValueError('AI record requires training metadata')
        rows=self.scores()
        row={'name':name.strip()[:16], 'type':kind, 'score':score, 'lines':lines, 'pieces':pieces,
             'date':datetime.now(timezone.utc).isoformat(timespec='seconds'), 'ruleset':'single-v0.2.1-iid'}
        if seconds is not None:
            if type(seconds) is not int or seconds<0: raise ValueError('Invalid duration')
            row['seconds']=seconds
        if kind=='ai': row['model']=model
        same = [r for r in rows if r['type']==kind and r['name'].casefold()==row['name'].casefold()]
        if same and (score, lines) <= (same[0]['score'], same[0].get('lines',0)):
            return False
        rows = [r for r in rows if r not in same]
        rows.append(row)
        rows=sorted(rows,key=rank_key)[:10]
        if row not in rows: return False
        write(self.scores_path,rows)
        return True
