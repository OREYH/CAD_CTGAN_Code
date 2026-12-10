"""Read ordered study pools and check that the original rows match the archive."""

import os
from glob import glob

import pandas as pd

from utils import artifact_directory, file_digest, has_files, read_json, write_json


def archive_identity(root, inputs, main_study):
    """Verify source files and fingerprint the archive for safe resumption."""

    folder = '02_Main_Experiments' if main_study else '03_Supplementary_Analyses'
    directory = os.path.join(root, folder)
    manifest = read_json(os.path.join(root, '01_Original_Data', 'source_manifest.json'))
    for item in manifest['files']:
        relative = item['file']
        if relative in inputs and inputs[relative] != item['sha256']:
            raise ValueError(f'Original split differs from the archived version: {relative}')

    files = glob(os.path.join(directory, '**', '*.csv'), recursive=True)
    if not files:
        raise FileNotFoundError(f'No archived pools in {directory}')
    return {
        'directory'  : directory,
        'main_study' : main_study,
        'files'      : {
            os.path.relpath(path, directory) : file_digest(path)
            for path in sorted(files)
        }
    }


def supplementary_pool(directory, dataset, method, config, original):
    """Match a pool to the exact training rows and recover ordered ROS draws."""

    split = config['train_split']
    fold = config['fold']
    folder = 'E2_Cross_Validation' if fold else 'E3_Epoch_Selection'
    indices = pd.read_csv(os.path.join(directory, folder, 'split_indices.csv'))
    selected = indices.loc[(indices.dataset == dataset) & (indices.fold == fold) & (indices.split == split)]
    if selected.row_id.tolist() != original.row_id.tolist():
        raise ValueError(f'Archived training rows differ for {dataset}, fold {fold}, {split}.')

    pools = pd.read_csv(os.path.join(directory, 'pool_manifest.csv'))
    match = pools.loc[(pools.dataset == dataset) & (pools.method == method)
                      & (pools.fold == fold) & (pools.training_split == split)]
    if len(match) != 1:
        raise ValueError(f'Expected one archived pool for {dataset}, {method}, fold {fold}, {split}.')
    record = match.iloc[0]
    pool = pd.read_csv(os.path.join(directory, record.file), float_precision='round_trip')
    if method == 'random_oversampling':
        draws = pool.loc[pool.dataset == dataset].sort_values('draw_order')
        pool = original.set_index('row_id').loc[draws.original_train_row_id].reset_index(drop=True)
    if len(pool) != record.n_added or len(original) != record.n_original:
        raise ValueError(f'Unexpected pool or training size in {record.file}')
    return pool, record.file, record.pool_id


def archived_pool(artifacts, archive, dataset, method, config, original):
    """Normalize archived rows for the shared training pipeline without fitting a generator."""

    directory = archive['directory']
    if archive['main_study']:
        if method != 'ctgan' or config['protocol'] != 'fixed':
            raise ValueError('The main study requires the fixed split and CTGAN.')
        source = os.path.join('Synthetic_Data', dataset + '_CTGAN.csv')
        pool = pd.read_csv(os.path.join(directory, source), float_precision='round_trip')
        pool = pool.drop(columns=['type', 'Set'], errors='ignore')
        key = archive['files'][source]
    else:
        pool, source, key = supplementary_pool(directory, dataset, method, config, original)

    if set(pool.columns) != set(original.columns) - {'row_id'} or len(pool) != 6 * len(original):
        raise ValueError(f'Unexpected columns or number of rows in {source}')
    destination = os.path.join(artifacts, 'augmentation', dataset, method, key)
    if not has_files(destination, 'pool.csv', 'fit.json'):
        pool['row_id'] = [f'{dataset}:{method}:{key}:{index}' for index in range(len(pool))]
        with artifact_directory(destination) as temporary:
            pool[original.columns].to_csv(os.path.join(temporary, 'pool.csv'), index=False)
            write_json(os.path.join(temporary, 'fit.json'), {
                'archive_file' : source,
                'fit_row_ids'  : original.row_id.tolist(),
                'added_rows'   : len(pool)
            })
    return os.path.join(destination, 'pool.csv')
