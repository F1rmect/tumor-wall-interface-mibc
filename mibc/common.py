"""Configuration, manifest and file helpers.

Patients are integers (``index``); the paths of the working directory are built by the pipeline scripts.
"""
import csv
import json
import os
from pathlib import Path

import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parents[1]/'configs'/'default.json'


def load_config(path=None):
    return json.loads(Path(path or DEFAULT_CONFIG).read_text())


def case_name(index):
    return f'case_{int(index):04d}'


def run_dir(work, variant, run_seed, fold):
    return Path(work)/f'runs/{variant}/seed{run_seed}/fold_{fold}'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    os.replace(tmp, path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def read_manifest(work):
    """Rows of manifest.csv ordered by index; ``index``, ``y`` and ``public`` as integers."""
    with open(Path(work)/'manifest.csv', encoding='utf-8-sig', newline='') as handle:
        rows = sorted(csv.DictReader(handle), key=lambda r: int(r['index']))
    assert [int(r['index']) for r in rows] == list(range(len(rows))), 'index must run from 0 to n - 1'
    for r in rows:
        r['index'], r['y'], r['public'] = int(r['index']), int(r['y']), int(r['public'])
    return rows


def clinical_raw(rows):
    """(n, 4): age, sex (1 male, 0 female) and their two missing flags; missing values are NaN."""
    out = []
    for r in rows:
        try:
            age = float(r['age'])
            age = age if 0 < age < 120 else float('nan')
        except (TypeError, ValueError):
            age = float('nan')
        sex = {'1': 1., '0': 0., 'M': 1., 'F': 0.}.get(str(r.get('sex', '')).strip(), float('nan'))
        out.append([age, sex, float(not np.isfinite(age)), float(not np.isfinite(sex))])
    return np.asarray(out, np.float32)


def clinical_state(rows, fit):
    """Imputation and scaling of age and sex, fitted on the training patients of a fold."""
    train = clinical_raw(rows)[fit, :2]
    medians = [float(np.nanmedian(train[:, j])) if np.isfinite(train[:, j]).any() else 0. for j in range(2)]
    train = np.where(np.isfinite(train), train, medians)
    return {'fit_indices': list(fit), 'medians': medians, 'mean': train.mean(0).tolist(),
            'std': np.maximum(train.std(0), .1).tolist()}


def clinical_input(rows, state):
    raw = clinical_raw(rows)
    raw[:, :2] = np.where(np.isfinite(raw[:, :2]), raw[:, :2], state['medians'])
    raw[:, :2] = (raw[:, :2]-np.array(state['mean']))/np.array(state['std'])
    return np.nan_to_num(raw).astype(np.float32)
