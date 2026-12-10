"""Train CUDA classifiers and reuse identical trials."""

import copy
import json
import os
import time
from types import SimpleNamespace

import cupy as cp
import joblib
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from cuml.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, roc_auc_score
from xgboost import XGBClassifier

from data import iter_training_inputs, transform_features
from train_tabnet import fit_tabnet, planned_updates
from utils import TARGETS, artifact_directory, fingerprint, has_files, read_json, read_yaml, write_csv, write_json


def fit_ml(name, config, data, seed):
    """Fit a GPU classifier and return positive class probabilities."""

    params = copy.deepcopy(config['model_params'])
    params['random_state'] = seed
    X, y, X_outer_test = data.X, data.y, data.X_evaluation

    if name in ('random_forest', 'xgboost'):
        if data.gpu_inputs is None:
            data.gpu_inputs = SimpleNamespace(
                X            = cp.asarray(X.to_numpy()),
                y            = cp.asarray(y, dtype=cp.int32),
                X_evaluation = cp.asarray(X_outer_test.to_numpy())
            )
        gpu_inputs = data.gpu_inputs

        if name == 'random_forest':
            if params['max_depth'] is None:
                params['max_depth'] = len(X) - 1
            model = RandomForestClassifier(**params)
        else:
            model = XGBClassifier(**params)
        model.fit(gpu_inputs.X, gpu_inputs.y)
        if name == 'xgboost':
            settings = json.loads(model.get_booster().save_config())
            if not settings['learner']['generic_param']['device'].startswith('cuda'):
                raise RuntimeError('XGBoost did not use CUDA.')
        probabilities = model.predict_proba(gpu_inputs.X_evaluation)[:, 1]
    elif name == 'lightgbm':
        model = lgb.train(params, lgb.Dataset(X, label=y), **config['train_params'])
        probabilities = model.predict(X_outer_test)
    elif name == 'catboost':
        model = CatBoostClassifier(**params)
        model.fit(Pool(X, label=y))
        probabilities = model.predict_proba(X_outer_test, task_type='GPU')[:, 1]
    else:
        raise ValueError(f'Unknown classifier: {name}')

    if isinstance(probabilities, cp.ndarray):
        probabilities = cp.asnumpy(probabilities)

    return model, probabilities


def model_settings(settings_path, names):
    """Load predictor settings."""

    return {
        name : read_yaml(os.path.join(settings_path, 'models', name + '.yaml'))
        for name in names
    }


def training_input(prepared, training, dataset, sources):
    """Identify the exact rows and pool prefix for a trial."""

    pool = sources['pool_file']
    key = fingerprint([prepared.key, prepared.pool_digests.get(pool), sources['added_rows']])
    target = TARGETS[dataset]
    return SimpleNamespace(
        key           = key,
        preprocessor  = prepared.preprocessor,
        X             = transform_features(training, prepared.preprocessor),
        y             = training[target].to_numpy(dtype=np.int64),
        X_evaluation  = prepared.X_evaluation,
        y_evaluation  = prepared.evaluation[target].to_numpy(dtype=np.int64),
        row_ids       = prepared.evaluation['row_id'],
        gpu_inputs    = None
    )


def trial_context(config, dataset, condition, mode, seed, training, sources, name='tabnet',
                  train_split='outer_train', **fields):
    """Describe the evaluation split and training condition."""

    experiment = config['experiment_id']
    fold = config['relative_path']
    identifier = f"{experiment}/{fold}/{dataset}/{name}/{mode}/{condition['condition']}/seed_{seed:03d}"
    target = training[TARGETS[dataset]]
    return {
        'experiment_id'    : experiment,
        'protocol'         : config['protocol'],
        'fold'             : config['fold'],
        'split_seed'       : config['split_seed'],
        'train_split'      : train_split,
        'evaluation_split' : 'inner_valid' if train_split == 'inner_train' else 'outer_test',
        'dataset'          : dataset,
        'model'            : name,
        **condition,
        'mode'             : mode,
        'seed'             : seed,
        'ctgan_seed'       : config['ctgan_seed'],
        'sampling_seed'    : config['sampling_seed'],
        'selected_epochs'  : None,
        'matched_ratio'    : 0,
        'trial_id'         : identifier,
        **sources,
        'n_train'          : len(training),
        'original_rows'    : len(training) - sources['added_rows'],
        'train_class_0'    : (target == 0).sum(),
        'train_class_1'    : (target == 1).sum(),
        **fields
    }


def fit_trial(name, model_config, data, seed, epochs, updates, inner):
    """Fit a predictor and score its evaluation rows."""

    if name != 'tabnet':
        model, probabilities = fit_ml(name, model_config, data, seed)
        return model, probabilities, {}

    inner_valid = (data.X_evaluation, data.y_evaluation) if inner else None
    model, details = fit_tabnet(model_config, data.preprocessor, data.X, data.y, seed, epochs,
                                inner_valid=inner_valid, updates=updates)
    probabilities = model.inner_valid_probabilities if inner else model.predict_proba(data.X_evaluation.to_numpy())[:, 1]
    return model, probabilities, details


def save_trial(directory, context, data, model, probabilities, details, seconds):
    """Save predictions, metrics and training records."""

    positive = probabilities if probabilities.ndim == 1 else probabilities[:, 1]
    predictions = pd.DataFrame({
        'protocol'         : context['protocol'],
        'fold'             : context['fold'],
        'train_split'      : context['train_split'],
        'evaluation_split' : context['evaluation_split'],
        'seed'             : context['seed'],
        'row_id'           : data.row_ids,
        'y_true'           : data.y_evaluation,
        'y_probability'    : positive
    })
    if probabilities.ndim == 2:
        predictions['y_probability_0'] = probabilities[:, 0]
    predictions.to_csv(os.path.join(directory, 'predictions.csv'), index=False)

    if context['model'] == 'tabnet':
        pd.DataFrame(model.epoch_records).to_csv(os.path.join(directory, 'epochs.csv'), index=False)
        write_json(os.path.join(directory, 'training.json'), {
            'train_split'      : context['train_split'],
            'evaluation_split' : context['evaluation_split'],
            **details
        })

    checkpoint = None
    if context['seed'] == 0:
        if context['model'] == 'tabnet':
            checkpoint = 'seed_000.zip'
            model.save_model(os.path.join(directory, 'seed_000'))
        else:
            checkpoint = 'seed_000.joblib'
            joblib.dump(model, os.path.join(directory, checkpoint))

    write_json(os.path.join(directory, 'result.json'), {
        'trial_id'     : context['trial_id'],
        'n_test'       : len(data.y_evaluation),
        'test_class_0' : (data.y_evaluation == 0).sum(),
        'test_class_1' : (data.y_evaluation == 1).sum(),
        'auroc'        : roc_auc_score(data.y_evaluation, positive),
        'log_loss'     : log_loss(data.y_evaluation, probabilities) if probabilities.ndim == 2 else None,
        'seconds'      : seconds,
        'checkpoint'   : checkpoint,
        **details
    })


def cached_trial(run_path, context, data, model_config, progress, epochs=None, updates=None):
    """Reuse a completed trial or train and save a new model."""

    name, seed = context['model'], context['seed']
    tabnet = name == 'tabnet'
    steps = planned_updates(model_config, len(data.y), epochs, updates) if tabnet else None
    key = fingerprint([data.key, name, seed, model_config, steps])
    relative = os.path.join('artifacts', 'trials', name, key)
    destination = os.path.join(run_path, relative)
    required = ['result.json', 'predictions.csv']
    if tabnet:
        required.extend(['training.json', 'epochs.csv'])
    if seed == 0:
        required.append('seed_000.zip' if tabnet else 'seed_000.joblib')
    reused = has_files(destination, *required)

    if not reused:
        started = time.perf_counter()
        inner = context['train_split'] == 'inner_train'
        model, probabilities, details = fit_trial(name, model_config, data, seed, epochs, updates, inner)
        if tabnet and details['total_steps'] != steps:
            raise RuntimeError('TabNet DataLoader length differs from the configured update schedule.')
        with artifact_directory(destination) as temporary:
            save_trial(temporary, context, data, model, probabilities, details, time.perf_counter() - started)
        del model
        if name in ('random_forest', 'xgboost'):
            cp.get_default_memory_pool().free_all_blocks()
        torch.cuda.empty_cache()

    result = read_json(os.path.join(destination, 'result.json'))
    source_id = result.pop('trial_id')
    if tabnet:
        result['requested_epochs'] = epochs if updates is None else None
    checkpoint = result['checkpoint']
    progress.advance(reused)
    return {
        **context,
        **result,
        'reused_from'  : source_id if source_id != context['trial_id'] else None,
        'checkpoint'   : os.path.join(relative, checkpoint) if checkpoint else None,
        'training_log' : os.path.join(relative, 'epochs.csv') if tabnet else None,
        'training'     : os.path.join(relative, 'training.json') if tabnet else None,
        'predictions'  : os.path.join(relative, 'predictions.csv')
    }


def run(run_path, config, dataset, prepared, progress, decisions=None, budgets=None):
    """Evaluate fixed, selected or matched training schedules."""

    settings = model_settings(os.path.join(run_path, 'settings'), config['models'])
    mode = config['tabnet_modes'][0]
    conditions = (
        (condition, training, sources, 0)
        for condition, training, sources in iter_training_inputs(prepared, config)
    )
    if budgets is not None:
        sources = {
            'original_file' : os.path.join(prepared.path, 'O.csv'),
            'pool_file'     : None,
            'added_rows'    : 0
        }
        conditions = [
            ({
                'method'    : 'original',
                'ratio'     : 0,
                'condition' : f'O_match_OS{ratio}'
            }, prepared.original, sources, ratio)
            for ratio in config['synthetic_multiples']
        ]

    results, indices = [], []
    for condition, training, sources, ratio in conditions:
        label = condition['condition']
        data = training_input(prepared, training, dataset, sources)
        indices.append(pd.DataFrame({
            'dataset'     : dataset,
            'train_split' : 'outer_train',
            'condition'   : label,
            'row_id'      : training['row_id']
        }))
        for name, model_config in settings.items():
            selected = decisions[label] if decisions is not None else None
            epochs = None
            if name == 'tabnet':
                epochs = selected if selected is not None else model_config['train_params']['max_epochs']
            for seed in range(config['iterations']):
                updates = budgets[(ratio, seed)] if budgets is not None else None
                context = trial_context(
                    config, dataset, condition, mode if name == 'tabnet' else 'fixed_params',
                    seed, training, sources, name=name, selected_epochs=selected, matched_ratio=ratio
                )
                progress.set_task(config, dataset, condition=label, model=name, seed=seed)
                results.append(cached_trial(run_path, context, data, model_config, progress, epochs, updates))

        if data.gpu_inputs is not None:
            data.gpu_inputs = None
            cp.get_default_memory_pool().free_all_blocks()

    return results, indices
