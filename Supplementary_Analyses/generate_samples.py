"""Prepare training splits and ordered augmentation pools."""

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sdv.single_table import CTGANSynthesizer
from sklearn.preprocessing import StandardScaler

from archive import archived_pool
from data import read_split, read_columns, fit_preprocessor, load_preprocessor, save_preprocessor, transform_features
from train_ctgan import run as train_ctgan
from utils import TARGETS, artifact_directory, file_digest, fingerprint, has_files, read_yaml, write_json


def resample_pool(training, columns, dataset, method, multiple, seed, neighbors):
    """Build shuffled blocks with the original class counts."""

    from imblearn.over_sampling import RandomOverSampler, SMOTENC

    target = TARGETS[dataset]
    X = training.drop(columns=[target, 'row_id']).copy()
    y = training[target]
    counts = y.value_counts().sort_index()
    strategy = {
        label : (multiple + 1) * count
        for label, count in counts.items() }

    scaler = None

    if method == 'smotenc':
        categorical = [name for name in columns.loc[columns['kind'] == 'categorical', 'name'] if name in X]
        numerical = [name for name in X if name not in categorical]
        scaler = StandardScaler().fit(X[numerical])
        X[numerical] = scaler.transform(X[numerical])
        sampler = SMOTENC(categorical_features=categorical, sampling_strategy=strategy,
                          random_state=seed, k_neighbors=neighbors)
    else:
        sampler = RandomOverSampler(sampling_strategy=strategy, random_state=seed, shrinkage=None)

    sampled_X, sampled_y = sampler.fit_resample(X, y)
    pool = sampled_X.iloc[len(training):].copy()
    if scaler is not None:
        pool[numerical] = scaler.inverse_transform(pool[numerical])

    pool[target] = sampled_y.iloc[len(training):].to_numpy()

    groups = {
        label : pool.loc[pool[target] == label]
        for label in counts.index }

    random = np.random.RandomState(seed)
    blocks = []
    for block in range(multiple):
        parts = [groups[label].iloc[block * count:(block + 1) * count] for label, count in counts.items()]
        part = pd.concat(parts, ignore_index=True)
        blocks.append(part.iloc[random.permutation(len(part))])

    return pd.concat(blocks, ignore_index=True), scaler


def augmentation_pool(artifacts, dataset, fit_key, training, columns, method, config, settings_path):
    """Cache an ordered pool for a specific training split and seed."""

    multiple = max(config['synthetic_multiples'])
    seed = config['sampling_seed']
    ctgan_params = read_yaml(os.path.join(settings_path, 'ctgan.yaml')) if method == 'ctgan' else None
    neighbors = config['smotenc']['k_neighbors'] if method == 'smotenc' else None
    ctgan_seed = config['ctgan_seed'] if method == 'ctgan' else None
    model_key = fingerprint([fit_key, ctgan_params, ctgan_seed])
    pool_key = fingerprint([fit_key, method, multiple, seed, neighbors, model_key])
    destination = os.path.join(artifacts, 'augmentation', dataset, method, pool_key)
    pool_file = os.path.join(destination, 'pool.csv')

    if has_files(destination, 'pool.csv', 'fit.json'):
        return pool_file

    if method == 'ctgan':
        checkpoint = os.path.join(artifacts, 'ctgan', dataset, model_key)
        if not has_files(checkpoint, 'CTGAN.pkl', 'fit.json', 'loss.csv', 'metadata.json'):
            with artifact_directory(checkpoint) as temporary:
                train_ctgan(training, columns, ctgan_params, ctgan_seed, temporary, config)

        model = CTGANSynthesizer.load(os.path.join(checkpoint, 'CTGAN.pkl'))
        model._model.set_device('cuda:0')
        model._set_random_state(seed)
        pool = model.sample(num_rows=multiple * len(training))
        del model
        torch.cuda.empty_cache()
        policy = 'generated_class_ratio'
    else:
        pool, _ = resample_pool(training, columns, dataset, method, multiple, seed, neighbors)
        checkpoint = None
        policy = 'original_training_ratio'

    pool['row_id'] = [f'{dataset}:{method}:{pool_key}:{index}' for index in range(len(pool))]
    with artifact_directory(destination) as temporary:
        pool[training.columns].to_csv(os.path.join(temporary, 'pool.csv'), index=False)
        write_json(os.path.join(temporary, 'fit.json'), {
            'checkpoint'         : checkpoint,
            'fit_row_ids'        : training['row_id'].tolist(),
            'sampling_seed'      : seed,
            'added_rows'         : len(pool),
            'class_ratio_policy' : policy,
            'numeric_scaler'     : 'StandardScaler, inverse transformed' if method == 'smotenc' else None
        })

    return pool_file


def prepare_dataset(input_path, split_path, run_path, dataset, config, progress):
    """Prepare original rows, evaluation data, encoding and augmentation pools."""

    train_split = config['train_split']
    evaluation_split = 'inner_valid' if train_split == 'inner_train' else 'outer_test'
    progress.set_task(config, dataset, train_split, prepare='data')
    original = read_split(input_path, split_path, dataset, config, train_split)
    evaluation = read_split(input_path, split_path, dataset, config, evaluation_split)
    columns = read_columns(os.path.join(run_path, 'settings'), dataset)
    artifacts = os.path.join(run_path, 'artifacts')
    fit_key = fingerprint([dataset, config['protocol'], config['fold'], train_split, original['row_id'].tolist()])
    data_key = fingerprint([fit_key, evaluation_split, evaluation['row_id'].tolist()])
    path = os.path.join(artifacts, 'data', dataset, train_split, data_key)

    if not has_files(path, 'O.csv', 'eval.csv', 'preprocessor.joblib', 'preprocessing_fit.json'):
        with artifact_directory(path) as temporary:
            original.to_csv(os.path.join(temporary, 'O.csv'), index=False)
            evaluation.to_csv(os.path.join(temporary, 'eval.csv'), index=False)
            preprocessor = fit_preprocessor(original, columns, dataset)
            save_preprocessor(temporary, preprocessor, original, config)

    pools = {}
    for method in config['augmentation_methods']:
        progress.set_task(config, dataset, train_split, prepare=method)
        if config.get('archive'):
            pools[method] = archived_pool(artifacts, config['archive'], dataset, method, config, original)
            continue
        pools[method] = augmentation_pool(artifacts, dataset, fit_key, original, columns, method, config,
                                          os.path.join(run_path, 'settings'))

    preprocessor = load_preprocessor(path)
    return SimpleNamespace(
        key          = data_key,
        path         = path,
        original     = original,
        evaluation   = evaluation,
        preprocessor = preprocessor,
        X_evaluation = transform_features(evaluation, preprocessor),
        pools        = pools,
        pool_digests = {
            path : file_digest(path)
            for path in pools.values()
        }
    )
