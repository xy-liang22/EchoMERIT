"""Small provenance helpers. All machine-specific paths come from paths.yaml."""
import hashlib
import json
import sys
from pathlib import Path

import yaml


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # New artifacts only; reruns must use a fresh name or explicitly resume.
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def load_paths(path):
    cfg = yaml.safe_load(Path(path).read_text())
    for key in ['data_root', 'processed_root', 'results_root', 'pretrained_root', 'cache_root']:
        if not Path(cfg[key]).is_dir():
            raise FileNotFoundError(f'Configured {key} is unavailable')
    return cfg
