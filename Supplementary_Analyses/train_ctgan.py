"""Fit CTGAN on original training rows."""

import os

import torch
from sdv.single_table import CTGANSynthesizer

from data import make_metadata, numerical_ranges
from utils import set_seed, write_json


def run(training, columns, params, seed, destination, config):
    """Save the fitted generator, loss history and training provenance."""

    data = training.drop(columns='row_id')
    set_seed(seed)
    metadata = make_metadata(data, columns)
    metadata.save_to_json(os.path.join(destination, 'metadata.json'))

    model = CTGANSynthesizer(metadata=metadata, **params)
    if not params['cuda'] or not torch.cuda.is_available():
        raise RuntimeError('CTGAN requires CUDA.')
    # Keep nested gradient computations on the calling thread.
    with torch.autograd.set_multithreading_enabled(False):
        model.fit(data)
    if next(model._model._generator.parameters()).device.type != 'cuda':
        raise RuntimeError('CTGAN did not use CUDA.')

    model.save(os.path.join(destination, 'CTGAN.pkl'))
    model._model.loss_values.to_csv(os.path.join(destination, 'loss.csv'), index=False)

    write_json(os.path.join(destination, 'fit.json'), {
        'protocol'             : config['protocol'],
        'fold'                 : config['fold'],
        'train_split'          : config['train_split'],
        'split_seed'           : config['split_seed'],
        'fit_source'           : 'split_original_train',
        'fit_row_ids'          : training['row_id'].tolist(),
        'fit_rows'             : len(training),
        'ckpt_fit_rows'        : model._model._data_sampler._data_length,
        'fit_columns'          : list(data.columns),
        'train_numeric_ranges' : numerical_ranges(data, columns),
        'seed'                 : seed,
        'parameters'           : model.get_parameters(),
        'device'               : next(model._model._generator.parameters()).device.type
    })
