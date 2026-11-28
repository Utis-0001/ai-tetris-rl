"""Project-local settings and scores; no network access."""
import json
from pathlib import Path
from datetime import datetime, timezone
import math

import sys
ROOT = (Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent) / 'data'
ACTIONS = ('left','right','cw','ccw','down','drop','hold')
DEFAULTS = {'p1': dict(zip(ACTIONS, ('left','right','up','z','down','space','c'))),
            'p2': dict(zip(ACTIONS, ('a','d','w','q','s','f','e')))}
RESERVED = {'escape','return','enter','p','r','tab','backspace','delete','unknown'}


def read(path, default):
    if not path.exists():
        return default
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    temp.replace(path)


def defaults():
    return {p: dict(b) for p,b in DEFAULTS.items()}


def validate_bindings(bindings):
    if set(bindings) != set(DEFAULTS):
        raise ValueError('Invalid players')
    keys = []
    for p in DEFAULTS:
        if set(bindings[p]) != set(ACTIONS):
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

    def settings(self):
        return validate_bindings(read(self.settings_path, defaults()))

    def save_settings(self, bindings):
        validate_bindings(bindings)
        write(self.settings_path, bindings)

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
