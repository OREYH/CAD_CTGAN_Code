"""Run supplementary CAD prediction analyses."""

import argparse
import fcntl
import importlib.metadata
import os
import shutil
import sys
from datetime import datetime, timezone
from glob import glob

from data import create_splits, experiment_units
from utils import ROOT, StageProgress, artifact_directory, file_digest, has_files, read_json, read_yaml, write_json


EXPERIMENTS = ('E2', 'E3', 'E4', 'E6')
SCHEMA_VERSION = 9


def read_experiment(run_path, experiment):
    """Read a saved experiment configuration."""

    folder = os.path.join(run_path, 'settings', 'experiments')
    paths = glob(os.path.join(folder, f'{experiment}_*.yaml'))
    if len(paths) != 1:
        raise ValueError(f'Expected one {experiment}_*.yaml in {folder}')
    config = read_yaml(paths[0])
    if config['experiment_id'] != experiment:
        raise ValueError(f'experiment_id must be {experiment}: {paths[0]}')
    if experiment == 'E3' and 0 not in config['selection']['seeds']:
        raise ValueError('E3 selection seeds must include 0 for the selected checkpoint.')

    if experiment in ('E3', 'E4') and config['reference_experiment'] != 'E0':
        raise ValueError(f'{experiment} requires E0 as reference_experiment.')

    config['archive'] = read_json(os.path.join(run_path, 'run.json'))['identity'].get('archive')
    return config


def run_identity(input_path, archive_path, main_study):
    """Fingerprint the inputs, code and runtime."""

    inputs = sorted(glob(os.path.join(input_path, '*', '*_original_*.csv')))
    if not inputs:
        raise FileNotFoundError(f'No original train/test CSVs under {input_path}. See README.md.')
    scripts = sorted(glob(os.path.join(ROOT, 'Supplementary_Analyses', '*.py')))
    packages = ['torch', 'cuml-cu12', 'cupy-cuda12x', 'xgboost', 'lightgbm', 'catboost',
                'pytorch-tabnet', 'sdv', 'ctgan', 'scikit-learn', 'numpy', 'pandas',
                'imbalanced-learn', 'sklearn-compat', 'rdt', 'joblib']
    scripts += glob(os.path.join(ROOT, 'Main_Experiments', '*.py'))
    identity = {
        'input_path' : input_path,
        'inputs'     : {
            os.path.relpath(path, input_path) : file_digest(path)
            for path in inputs
        },
        'code'       : {
            os.path.basename(path) : file_digest(path)
            for path in scripts
        },
        'python'     : sys.version,
        'packages'   : {
            package : importlib.metadata.version(package)
            for package in packages
        }
    }

    if archive_path:
        from archive import archive_identity

        identity['archive'] = archive_identity(os.path.abspath(archive_path), identity['inputs'], main_study)
    return identity


def configuration_hashes(settings_path):
    """Hash each saved model and experiment configuration."""

    paths = sorted(glob(os.path.join(settings_path, '**', '*.yaml'), recursive=True))
    paths += glob(os.path.join(settings_path, 'features', '*.csv'))
    return {
        os.path.relpath(path, settings_path) : file_digest(path)
        for path in paths
    }


def initialize_run(run_path, input_path, settings_path, archive_path, main_study):
    """Create a run or check whether it can safely resume."""

    if not os.path.exists(run_path):
        identity = run_identity(os.path.abspath(input_path), archive_path, main_study)
        settings_path = os.path.abspath(settings_path or os.path.join(ROOT, 'Configuration'))
        info = {
            'schema_version'        : SCHEMA_VERSION,
            'created_at'            : datetime.now(timezone.utc).isoformat(),
            'identity'              : identity,
            'settings'              : configuration_hashes(settings_path),
            'completed_experiments' : []
        }
        with artifact_directory(run_path) as temporary:
            shutil.copytree(settings_path, os.path.join(temporary, 'settings'))
            write_json(os.path.join(temporary, 'run.json'), info)
        return info

    info = read_json(os.path.join(run_path, 'run.json'))
    if info.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('This run uses an archived format. Choose a new --run_id.')

    identity = run_identity(os.path.abspath(input_path), archive_path, main_study)
    saved_settings = os.path.join(run_path, 'settings')
    if (identity != info['identity']
            or configuration_hashes(saved_settings) != info['settings']
            or (settings_path and configuration_hashes(settings_path) != info['settings'])):
        raise ValueError('Inputs, settings, code, or environment changed. Choose a new --run_id.')

    return info


def split_directory(run_path, input_path, config, units):
    """Prepare split assignments and class counts."""

    path = os.path.join(run_path, config['experiment_id'])
    os.makedirs(path, exist_ok=True)
    if not has_files(path, 'split_indices.csv', 'split_counts.csv'):
        create_splits(input_path, path, config, units)

    return path


def reference_config(config, baseline):
    """Restrict the reference runs to the required models, ratios and seeds."""

    shared_pool = (
        'ctgan' in config['augmentation_methods']
        and 'ctgan' in baseline['augmentation_methods']
        and config['ctgan_seed'] == baseline['ctgan_seed']
        and config['sampling_seed'] == baseline['sampling_seed']
        and max(config['synthetic_multiples'], default=0) <= max(baseline['synthetic_multiples'], default=0)
    )
    ratios = [ratio for ratio in config['synthetic_multiples'] if ratio in baseline['synthetic_multiples']]
    names = [name for name in config['models'] if name in baseline['models']]
    datasets = [dataset for dataset in config['datasets'] if dataset in baseline['datasets']]
    iterations = min(config['iterations'], baseline['iterations'])

    if config['experiment_id'] in ('E3', 'E4') and (
        config['protocol'] != baseline['protocol'] or not shared_pool
        or len(ratios) != len(config['synthetic_multiples']) or len(names) != len(config['models'])
        or len(datasets) != len(config['datasets']) or iterations != config['iterations']
        or 'fixed_epochs' not in baseline['tabnet_modes']
    ):
        raise ValueError('E0 must cover the requested split, CTGAN conditions, TabNet, and seeds for E3/E4.')

    if config['experiment_id'] == 'E6':
        shared_pool = shared_pool and max(config['synthetic_multiples'], default=0) == max(
            baseline['synthetic_multiples'], default=0
        )
    return dict(
        baseline,
        datasets             = datasets,
        models               = names,
        iterations           = iterations,
        augmentation_methods = ['ctgan'] if shared_pool and ratios else [],
        synthetic_multiples  = ratios
    )


def run_reference(run_path, input_path, config, baseline, dataset, progress):
    """Prepare shared fixed-split reference data and results."""

    from generate_samples import prepare_dataset
    from train import run as run_predictions

    comparison = reference_config(config, baseline)
    if config['protocol'] != baseline['protocol']:
        return None, []
    if dataset not in comparison['datasets'] or not comparison['models'] or not comparison['iterations']:
        return None, []

    units = experiment_units(baseline)
    split_path = split_directory(run_path, input_path, baseline, units)
    reference = dict(comparison, **dict(units[0], iterations=comparison['iterations']))
    preparation = dict(
        reference,
        train_split         = 'outer_train',
        synthetic_multiples = baseline['synthetic_multiples']
    )
    prepared = prepare_dataset(input_path, split_path, run_path, dataset, preparation, progress)
    rows, _ = run_predictions(run_path, reference, dataset, prepared, progress)
    return prepared, rows


def run_experiment(run_path, info, experiment):
    """Run selection, evaluation and aggregation."""

    from generate_samples import prepare_dataset
    from organize_result import combine, run as summarize, save_classification
    from select_epochs import run as select_epochs
    from train import run as run_predictions

    # Share the fixed-split predictor settings, but label main-study refits separately.
    config = read_experiment(run_path, 'E0' if experiment == 'Main' else experiment)
    if experiment == 'Main':
        config.update(experiment_id='Main', ctgan_seed=None, sampling_seed=None)
    units = experiment_units(config)
    input_path = info['identity']['input_path']
    experiment_path = split_directory(run_path, input_path, config, units)
    reference_id = config['reference_experiment']
    baseline = read_experiment(run_path, reference_id) if reference_id else None

    with StageProgress(experiment) as progress:
        for unit in units:
            unit_config = dict(config, **unit)
            unit_path = os.path.join(experiment_path, unit['relative_path'])
            results, indices = [], []
            for dataset in config['datasets']:
                reference_data, reference_rows = None, []
                if baseline is not None:
                    reference_data, reference_rows = run_reference(
                        run_path, input_path, unit_config, baseline, dataset, progress
                    )

                prepared = reference_data
                if experiment not in ('E3', 'E4'):
                    prepared = prepare_dataset(
                        input_path, experiment_path, run_path, dataset,
                        dict(unit_config, train_split='outer_train'), progress
                    )
                decisions, budgets = None, None
                if experiment == 'E3':
                    inner = prepare_dataset(
                        input_path, experiment_path, run_path, dataset,
                        dict(unit_config, train_split='inner_train'), progress
                    )
                    decisions = select_epochs(run_path, unit_path, unit_config, dataset, inner, progress)
                if experiment == 'E4':
                    budgets = {
                        (row['ratio'], row['seed']) : row['optimizer_steps']
                        for row in reference_rows if row['method'] == 'ctgan'
                    }

                rows, fit_rows = run_predictions(
                    run_path, unit_config, dataset, prepared, progress, decisions, budgets
                )
                if experiment in ('E3', 'E4'):
                    results.extend(reference_rows)
                results.extend(rows)
                indices.extend(fit_rows)

            save_classification(unit_path, run_path, results, indices)
            summarize(unit_path)

        combine(experiment_path, units)
        progress.write(f'{experiment}: trained={progress.trained}, reused={progress.reused}')

    if experiment not in info['completed_experiments']:
        info['completed_experiments'].append(experiment)
        write_json(os.path.join(run_path, 'run.json'), info)


def main(main_study=False):
    """Parse arguments, lock the run and execute the requested stages."""

    description = 'Refit predictors using the archived main-study pools.' if main_study else __doc__
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--run_id', required=True)
    if not main_study:
        parser.add_argument('--stage', nargs='+', choices=('E0', *EXPERIMENTS, 'all'), default=['all'],
                            help='all runs E2, E3, E4 and E6, including their required reference trials.')
    parser.add_argument('--input_path', required=True, help='Directory containing the original split CSVs.')
    parser.add_argument('--settings_path')
    parser.add_argument('--output_path', default=os.path.join(ROOT, 'Results'))
    parser.add_argument('--archive', required=main_study, help='Use ordered pools from this Zenodo root.')
    args = parser.parse_args()
    if not args.run_id or args.run_id in ('.', '..') or os.path.basename(args.run_id) != args.run_id:
        parser.error('--run_id must be a single folder name.')
    if main_study:
        args.stage = ['Main']
    if 'all' in args.stage and args.stage != ['all']:
        parser.error('--stage all must be used by itself.')
    experiments = EXPERIMENTS if args.stage == ['all'] else list(dict.fromkeys(args.stage))

    output_path = os.path.abspath(args.output_path)
    lock_path = os.path.join(output_path, '.locks')
    os.makedirs(lock_path, exist_ok=True)
    run_path = os.path.join(output_path, args.run_id)
    with open(os.path.join(lock_path, f'{args.run_id}.lock'), 'a', encoding='utf-8') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        info = initialize_run(run_path, args.input_path, args.settings_path, args.archive, main_study)

        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('A working CUDA GPU is required.')
        torch.cuda.set_device(0)
        for experiment in experiments:
            run_experiment(run_path, info, experiment)


if __name__ == '__main__':
    main()
