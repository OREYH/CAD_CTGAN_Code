"""Build evaluation splits and fit training-only transformations."""

import os
from itertools import groupby
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import StratifiedKFold, train_test_split
from sdv.metadata import Metadata

from utils import TARGETS, write_csv, write_json, training_splits, training_conditions


def read_original(input_path, dataset, split):
    """Read a fixed split and assign stable source row IDs."""

    path = os.path.join(input_path, dataset, f'{dataset}_original_{split}.csv')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Missing original split: {path}. See the input requirements in README.md.')
    frame = pd.read_csv(path).drop(columns=['type', 'Set'], errors='ignore')

    frame['row_id'] = [f'{dataset}:{split}:{index}' for index in range(len(frame))]

    return frame


def read_columns(settings_path, dataset):
    """Read feature names and types."""

    return pd.read_csv(os.path.join(settings_path, 'features', f'{dataset}.csv'))


def experiment_units(config):
    """Define the fixed split or cross-validation folds."""

    folds = range(1, config['cv_folds'] + 1) if config['protocol'] == 'cv' else [0]
    return [
        {
            'protocol'      : config['protocol'],
            'fold'          : fold,
            'split_seed'    : config['split_seed'],
            'relative_path' : os.path.join('cv', f'fold_{fold:02d}') if fold else 'fixed',
            'iterations'    : config['iterations'],
            'tabnet_modes'  : config['tabnet_modes']
        }
        for fold in folds
    ]


def create_splits(input_path, run_path, config, units):
    """Save row assignments and class counts."""

    records, counts = [], []

    for dataset in config['datasets']:
        original_train = read_original(input_path, dataset, 'train')
        original_test = read_original(input_path, dataset, 'test')
        frame = pd.concat([original_train, original_test], ignore_index=True)
        target = frame[TARGETS[dataset]]

        cv_splits = []
        if any(unit['protocol'] == 'cv' for unit in units):
            splitter = StratifiedKFold(n_splits=config['cv_folds'], shuffle=True,
                                      random_state=config['split_seed'])
            cv_splits = list(splitter.split(frame, target))

        for unit in units:
            if unit['protocol'] == 'fixed':
                train_indices = np.arange(len(original_train))
                test_indices = np.arange(len(original_train), len(frame))
            else:
                train_indices, test_indices = cv_splits[unit['fold'] - 1]

            splits = SimpleNamespace(
                outer_train = train_indices,
                outer_test  = test_indices
            )

            unit_config = dict(config, **unit)
            if 'inner_train' in training_splits(unit_config):
                splits.inner_train, splits.inner_valid = train_test_split(
                    train_indices, test_size=config['selection']['inner_valid_fraction'],
                    stratify=target.iloc[train_indices],
                    random_state=config['selection']['split_seed'])

            for split, indices in vars(splits).items():
                selected = pd.DataFrame({
                    'dataset'          : dataset,
                    'row_id'           : frame['row_id'].iloc[indices],
                    'protocol'         : unit['protocol'],
                    'fold'             : unit['fold'],
                    'split_seed'       : unit['split_seed'],
                    'inner_split_seed' : config['selection']['split_seed'] if split.startswith('inner_') else None,
                    'split'            : split
                })
                records.append(selected)

                labels = target.iloc[indices]
                counts.append({
                    'protocol'   : unit['protocol'],
                    'fold'       : unit['fold'],
                    'split'      : split,
                    'split_seed' : unit['split_seed'],
                    'dataset'    : dataset,
                    'rows'       : len(indices),
                    'class_0'    : (labels == 0).sum(),
                    'class_1'    : (labels == 1).sum()
                })

    write_csv(os.path.join(run_path, 'split_indices.csv'), pd.concat(records, ignore_index=True))
    write_csv(os.path.join(run_path, 'split_counts.csv'), pd.DataFrame(counts))


def read_split(input_path, run_path, dataset, config, split):
    """Restore the recorded order of a split."""

    frame = pd.concat([read_original(input_path, dataset, split) for split in ['train', 'test']],
                      ignore_index=True).set_index('row_id', drop=False)

    indices = pd.read_csv(os.path.join(run_path, 'split_indices.csv'))
    selected = indices.loc[(indices['dataset'] == dataset) & (indices['protocol'] == config['protocol'])
                           & (indices['fold'] == config['fold']) & (indices['split'] == split), 'row_id']

    return frame.loc[selected].reset_index(drop=True)


def iter_training_inputs(prepared, config):
    """Append nested prefixes of each ordered augmentation pool."""

    original = prepared.original
    conditions = training_conditions(config)
    for method, method_conditions in groupby(conditions, key=lambda condition: condition['method']):
        method_conditions = list(method_conditions)
        pool_file = prepared.pools[method] if method != 'original' else None
        pool = None
        if pool_file is not None:
            max_ratio = max(condition['ratio'] for condition in method_conditions)
            pool = pd.read_csv(pool_file, nrows=len(original) * max_ratio)

        for condition in method_conditions:
            added_rows = len(original) * condition['ratio']
            training = original
            if pool is not None:
                if len(pool) < added_rows:
                    raise ValueError(f'Expected {added_rows} augmentation rows: {pool_file}')
                # Preserve pool order and repeated draws across nested OS conditions.
                training = pd.concat([original, pool.iloc[:added_rows]], ignore_index=True)

            yield condition, training, {
                'original_file' : os.path.join(prepared.path, 'O.csv'),
                'pool_file'     : pool_file,
                'added_rows'    : added_rows
            }


def make_metadata(training_data, columns):
    """Build CTGAN metadata from training rows and feature types."""

    metadata = Metadata.detect_from_dataframe(training_data, table_name='table', infer_keys=None)

    for column, kind in zip(columns['name'], columns['kind']):
        metadata.update_column(column_name=column, table_name='table', sdtype=kind)

    return metadata


def numerical_ranges(training_data, columns):
    """Record numeric bounds in the training split."""

    names = columns.loc[columns['kind'] == 'numerical', 'name']

    return {
        name : {
            'min' : training_data[name].min(),
            'max' : training_data[name].max()
        }
        for name in names
    }


def fit_preprocessor(original_train, columns, dataset):
    """Fit the encoder on original training rows and reserve index zero for unknown categories."""

    features = [name for name in original_train if name not in [TARGETS[dataset], 'row_id']]
    cat_cols = [name for name in columns.loc[columns['kind'] == 'categorical', 'name'] if name in features]

    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, dtype=np.float32)
    encoder.fit(original_train[cat_cols])

    return SimpleNamespace(
        features = features,
        cat_cols = cat_cols,
        encoder  = encoder,
        cat_idxs = [features.index(name) for name in cat_cols],
        cat_dims = [len(values) + 1 for values in encoder.categories_]
    )


def load_preprocessor(directory):
    """Load the fitted encoder and feature definitions."""

    return joblib.load(os.path.join(directory, 'preprocessor.joblib'))


def transform_features(frame, preprocessor):
    """Encode features and map unknown categories to zero."""

    values = frame[preprocessor.features].copy()

    cat_cols = preprocessor.cat_cols
    values[cat_cols] = preprocessor.encoder.transform(frame[cat_cols]) + 1

    return values.astype(np.float32)


def save_preprocessor(directory, preprocessor, original_train, config):
    """Save preprocessing and its training provenance."""

    joblib.dump(preprocessor, os.path.join(directory, 'preprocessor.joblib'))

    write_json(os.path.join(directory, 'preprocessing_fit.json'),
        {
            'protocol'                       : config['protocol'],
            'fold'                           : config['fold'],
            'train_split'                    : config['train_split'],
            'fit_source'                     : 'split_original_train',
            'fit_row_ids'                    : original_train['row_id'].tolist(),
            'feature_columns'                : preprocessor.features,
            'unknown_feature_category_index' : 0,
            'categories'                     : {
                name : values.tolist()
                for name, values in zip(preprocessor.cat_cols, preprocessor.encoder.categories_)
            },
            'cat_idxs'                       : preprocessor.cat_idxs,
            'cat_dims'                       : preprocessor.cat_dims
        })
