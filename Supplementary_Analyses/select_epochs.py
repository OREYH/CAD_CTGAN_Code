"""Select TabNet training duration by final validation AUROC."""

import os
import shutil

import pandas as pd

from data import iter_training_inputs
from train import cached_trial, model_settings, training_input, trial_context
from utils import write_csv, write_json


def choose_epoch(trials):
    """Maximize mean validation AUROC, breaking ties in favor of fewer epochs."""

    means = trials.groupby('epochs', as_index=False)['auroc'].mean()
    ordered = means.sort_values(['auroc', 'epochs'], ascending=[False, True])

    return ordered['epochs'].iloc[0].item(), means


def run(run_path, unit_path, config, dataset, prepared, progress):
    """Fit independent schedules and save the selection evidence."""

    selection = config['selection']
    model_config = model_settings(os.path.join(run_path, 'settings'), ['tabnet'])['tabnet']
    decisions = {}
    for condition, training, sources in iter_training_inputs(prepared, config):
        name = condition['condition']
        data = training_input(prepared, training, dataset, sources)
        destination = os.path.join(unit_path, 'selection', dataset, name)
        os.makedirs(destination, exist_ok=True)

        trials = []
        for epochs in selection['epochs']:
            for seed in selection['seeds']:
                context = trial_context(
                    config, dataset, condition, f'candidate_{epochs}', seed, training, sources,
                    train_split='inner_train', epochs=epochs
                )
                progress.set_task(config, dataset, 'inner_train', condition=name, epochs=epochs, seed=seed)
                trials.append(cached_trial(run_path, context, data, model_config, progress, epochs=epochs))

        trials = pd.DataFrame(trials)
        selected, means = choose_epoch(trials)
        decisions[name] = selected
        checkpoint = trials.loc[(trials['epochs'] == selected) & (trials['seed'] == 0), 'checkpoint'].iloc[0]
        selected_model = os.path.join(destination, 'selected_seed_000.zip')
        shutil.copyfile(os.path.join(run_path, checkpoint), selected_model + '.tmp')
        os.replace(selected_model + '.tmp', selected_model)
        write_csv(os.path.join(destination, 'trials.csv'), trials)
        write_csv(os.path.join(destination, 'candidate_means.csv'), means)
        write_json(os.path.join(destination, 'decision.json'), {
            'protocol'             : config['protocol'],
            'fold'                 : config['fold'],
            'dataset'              : dataset,
            'train_split'          : 'inner_train',
            'evaluation_split'     : 'inner_valid',
            **condition,
            'selected_epochs'      : selected,
            'rule'                 : 'Highest mean final-epoch inner valid AUROC; exact ties choose fewer epochs',
            'selection_seeds'      : selection['seeds'],
            'candidate_epochs'     : selection['epochs'],
            'upper_bound_selected' : selected == max(selection['epochs']),
            'fit_row_ids'          : training['row_id'].tolist(),
            'inner_valid_row_ids'  : data.row_ids.tolist(),
            **sources,
            'checkpoint'           : 'selected_seed_000.zip'
        })

    return decisions
