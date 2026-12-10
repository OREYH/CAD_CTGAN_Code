"""Summarize AUROC and paired differences."""

import os

import pandas as pd

from utils import write_csv, write_json


KEYS = ['dataset', 'model', 'mode', 'method', 'ratio', 'condition', 'matched_ratio']


def save_tables(directory, summary):
    """Write one table per dataset and training mode."""

    for dataset, selected in summary.groupby('dataset', sort=False):
        table = selected.pivot(index=['model', 'mode'], columns='condition', values='mean_auroc')
        write_csv(os.path.join(directory, dataset + '_auroc.csv'), table, index=True)
        write_csv(os.path.join(directory, dataset + '_auroc_percent.csv'), (table * 100).round(2), index=True)


def paired_differences(results):
    """Pair scores within the same split, predictor and seed."""

    records = []
    for _, group in results.groupby(['protocol', 'fold', 'dataset', 'model', 'seed'], sort=False):
        lookup = {
            (row['mode'], row['condition']) : row
            for row in group.to_dict('records')
        }
        for row in group.to_dict('records'):
            comparisons = []
            if row['method'] != 'original':
                comparisons.append(('augmentation_minus_O', (row['mode'], 'O')))
            # Figure S2 compares methods at the same ratio, within each model and seed.
            if row['method'] == 'ctgan':
                for method in ('random_oversampling', 'smotenc'):
                    condition = f"{method}_OS{row['ratio']}"
                    comparisons.append(('ctgan_minus_' + method, (row['mode'], condition)))
            if row['mode'] == 'selected_epochs':
                comparisons.append(('selected_minus_fixed', ('fixed_epochs', row['condition'])))
            if row['model'] == 'tabnet' and row['mode'] == 'fixed_epochs' and row['ratio'] > 0:
                comparisons.append(('augmentation_minus_matched', ('matched_updates', f"O_match_OS{row['ratio']}")))

            for comparison, key in comparisons:
                if key not in lookup:
                    continue
                reference = lookup[key]
                records.append({
                    **{
                        name : row[name]
                        for name in ['protocol', 'fold', 'seed'] + KEYS
                    },
                    'comparison'         : comparison,
                    'trial_id'           : row['trial_id'],
                    'reference_trial_id' : reference['trial_id'],
                    'auroc'              : row['auroc'],
                    'reference_auroc'    : reference['auroc'],
                    'difference'         : row['auroc'] - reference['auroc']
                })

    return pd.DataFrame(records, columns=['protocol', 'fold', 'seed'] + KEYS + [
        'comparison', 'trial_id', 'reference_trial_id', 'auroc', 'reference_auroc', 'difference'])


def save_classification(unit_path, run_path, rows, indices):
    """Collect predictions, metrics and training row IDs."""

    directory = os.path.join(unit_path, 'classification')
    os.makedirs(directory, exist_ok=True)
    results = pd.DataFrame(rows)

    groups = ['dataset', 'model', 'mode', 'condition']
    for parts, group in results.groupby(groups, sort=False):
        relative = os.path.join(*parts, 'predictions.csv')
        destination = os.path.join(directory, relative)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        predictions = [pd.read_csv(os.path.join(run_path, path)) for path in group['predictions']]
        write_csv(destination, pd.concat(predictions, ignore_index=True))
        results.loc[group.index, 'predictions'] = relative

    write_csv(os.path.join(directory, 'fit_indices.csv'), pd.concat(indices, ignore_index=True))
    write_csv(os.path.join(directory, 'run_metrics.csv'), results)
    write_json(os.path.join(directory, 'fit_split.json'), {
        'train_split'                : 'outer_train',
        'evaluation_split'           : 'outer_test',
        'fit_indices'                : 'fit_indices.csv',
        'feature_encoder_fit_source' : 'outer train original rows only',
        'outer_test_used_for'        : 'final predictions and AUROC only'
    })


def run(unit_path):
    """Summarize scores across seeds within one split."""

    directory = os.path.join(unit_path, 'summary')
    os.makedirs(directory, exist_ok=True)
    results = pd.read_csv(os.path.join(unit_path, 'classification', 'run_metrics.csv'))
    grouped = results.groupby(['protocol', 'fold'] + KEYS, sort=False)['auroc']
    summary = grouped.agg(seed_runs='count', mean_auroc='mean', seed_sd_auroc='std').reset_index()
    write_csv(os.path.join(directory, 'mean_auroc.csv'), summary)
    save_tables(directory, summary)
    write_csv(os.path.join(directory, 'paired_differences.csv'), paired_differences(results))


def combine(experiment_path, units):
    """Average fold summaries with equal weights and report paired differences."""

    directory = os.path.join(experiment_path, 'summary')
    os.makedirs(directory, exist_ok=True)
    sources = [os.path.join(experiment_path, unit['relative_path'], 'summary') for unit in units]
    summaries = pd.concat([pd.read_csv(os.path.join(path, 'mean_auroc.csv')) for path in sources], ignore_index=True)
    paired = pd.concat([pd.read_csv(os.path.join(path, 'paired_differences.csv')) for path in sources], ignore_index=True)
    write_csv(os.path.join(directory, 'paired_differences.csv'), paired)

    cv = units[0]['protocol'] == 'cv'
    summary = summaries
    if cv:
        write_csv(os.path.join(directory, 'fold_metrics.csv'), summaries)
        grouped = summaries.groupby(KEYS, sort=False)['mean_auroc']
        summary = grouped.agg(folds='count', mean_auroc='mean', fold_sd_auroc='std').reset_index()
    write_csv(os.path.join(directory, 'mean_auroc.csv'), summary)
    save_tables(directory, summary)

    keys = ['comparison'] + KEYS
    fold_pairs = paired.groupby(['fold'] + keys, sort=False)['difference']
    fold_pairs = fold_pairs.agg(seed_pairs='count', mean_difference='mean', seed_sd_difference='std').reset_index()
    if cv:
        write_csv(os.path.join(directory, 'paired_fold_metrics.csv'), fold_pairs)
        grouped = fold_pairs.groupby(keys, sort=False)['mean_difference']
        fold_pairs = grouped.agg(folds='count', mean_difference='mean', fold_sd_difference='std').reset_index()
    write_csv(os.path.join(directory, 'paired_mean_differences.csv'), fold_pairs)
