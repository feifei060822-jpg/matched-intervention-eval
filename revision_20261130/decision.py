"""Cause-blind, paired validation choice and a separate hold-out audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

BASE = 'retain'


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def assess(ledger, eligible, margin):
    base = np.asarray(ledger[BASE], dtype=float)
    if len(base) < 3 or base.ndim != 1 or not np.isfinite(base).all() or (base < 0).any():
        raise ValueError('Need three or more finite, nonnegative paired block losses')
    result = {}
    for name in eligible:
        candidate = np.asarray(ledger[name], dtype=float)
        if candidate.shape != base.shape or not np.isfinite(candidate).all() or (candidate < 0).any():
            raise ValueError(f'Invalid paired scores for {name}')
        diff = base - candidate
        mean = float(diff.mean())
        count = int((diff > 0).sum())
        result[name] = dict(gain=mean, wins=count, blocks=len(base),
                            passes=mean > 0 and mean >= margin and 3 * count >= 2 * len(base))
    return result


def choose(ledger, ordered, permission):
    """Input is keyed on policy, not on putative cause or oracle quantities."""
    eligible = [a for a in ordered if a in permission]
    if len(eligible) != len(set(eligible)) or BASE in eligible:
        raise ValueError('Need an ordered unique menu of alternatives')
    margin = 0.02 * float(np.mean(ledger[BASE]))
    stats = assess(ledger, eligible, margin)
    best = max((v['gain'] for v in stats.values() if v['passes']), default=None)
    alternatives = [a for a, v in stats.items() if v['passes'] and best - v['gain'] <= margin]
    return dict(selected=alternatives[0] if alternatives else BASE, near_ties=alternatives,
                eligible=eligible, validation=stats, margin=margin)


def verify(receipt, ledger):
    stats = assess(ledger, receipt['eligible'], receipt['margin'])
    action = receipt['selected']
    effective = [a for a, z in stats.items() if z['passes']]
    selected = stats.get(action)
    return dict(selected=action, supported=bool(selected and selected['passes']),
                unsupported=bool(selected and not selected['passes']),
                harmful=bool(selected and selected['gain'] < 0),
                missed=action == BASE and bool(effective), no_verified_repair=not effective,
                effective=effective, test=stats)
