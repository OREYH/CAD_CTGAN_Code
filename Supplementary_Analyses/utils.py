"""Shared progress, file and reproducibility utilities."""

import hashlib
import json
import os
import random
import time
from contextlib import contextmanager
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TARGETS = {
    'Cleveland' : 'target',
    'FHS'       : 'TenYearCHD',
    'SAHeart'   : 'chd'
}


class StageProgress(tqdm):
    """Display current tasks and counts of new and cached trials."""

    def __init__(self, experiment):
        """Initialize progress counters."""

        super().__init__(desc=experiment, unit='job', dynamic_ncols=True)
        self.trained = 0
        self.reused = 0
        self.task = ''

    def set_task(self, config, dataset, train_split='outer_train', **fields):
        """Describe the current dataset, split and condition."""

        parts = [dataset, config['protocol'], f"fold={config['fold']}", train_split]
        parts.extend(f'{key}={value}' for key, value in fields.items())
        self.task = ' / '.join(parts)
        self.show_task()

    def show_task(self):
        """Refresh the progress bar."""

        self.set_postfix_str(f'trained={self.trained}, reused={self.reused} | {self.task}')

    def advance(self, reused):
        """Count a completed trial."""

        if reused:
            self.reused += 1
        else:
            self.trained += 1
        self.update()
        self.show_task()


def read_yaml(path):
    """Read YAML settings."""

    with open(path, encoding='utf-8') as stream:
        return yaml.safe_load(stream)


def read_json(path):
    """Read a JSON record."""

    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, value):
    """Write JSON atomically."""

    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=lambda item: item.item())
        stream.write('\n')
    os.replace(temporary, path)


def write_csv(path, frame, index=False):
    """Write CSV atomically."""

    temporary = path + '.tmp'
    frame.to_csv(temporary, index=index)
    os.replace(temporary, path)


def fingerprint(value):
    """Hash settings and ordered inputs."""

    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), default=lambda item: item.item())
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def file_digest(path):
    """Compute a file SHA-256 digest."""

    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def has_files(directory, *names):
    """Check that all required artifacts exist and contain data."""

    paths = [os.path.join(directory, name) for name in names]
    return all(os.path.isfile(path) and os.path.getsize(path) > 0 for path in paths)


@contextmanager
def artifact_directory(destination):
    """Publish a directory only after all artifacts are complete."""

    parent = os.path.dirname(destination)
    os.makedirs(parent, exist_ok=True)

    with TemporaryDirectory(dir=parent, prefix='.pending-') as temporary:
        yield temporary
        if os.path.exists(destination):
            raise FileExistsError(f'Incomplete output at {destination}. Use a new run ID.')
        # Windows can briefly lock a completed directory on a WSL-mounted drive.
        for attempt in range(7):
            try:
                os.replace(temporary, destination)
                break
            except PermissionError:
                if attempt == 6:
                    raise
                time.sleep(0.1 * 2 ** attempt)


def set_seed(seed):
    """Seed Python, NumPy and PyTorch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def training_splits(config):
    """List training roles for this experiment."""

    return ['outer_train', 'inner_train'] if 'selected_epochs' in config['tabnet_modes'] else ['outer_train']


def training_conditions(config):
    """Enumerate original and augmented training conditions."""

    conditions = [{
        'method'    : 'original',
        'ratio'     : 0,
        'condition' : 'O'
    }]
    for method in config['augmentation_methods']:
        for ratio in config['synthetic_multiples']:
            conditions.append({
                'method'    : method,
                'ratio'     : ratio,
                'condition' : f'{method}_OS{ratio}'
            })

    return conditions
