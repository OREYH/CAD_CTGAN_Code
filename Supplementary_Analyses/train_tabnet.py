"""Match TabNet optimizer updates and OneCycleLR schedule lengths."""

import copy
import importlib
import math
from itertools import islice

from pytorch_tabnet.callbacks import Callback, LRSchedulerCallback
from pytorch_tabnet.tab_model import TabNetClassifier


class EpochLog(Callback):
    """Track epoch losses, validation metrics and learning rates."""

    def on_epoch_begin(self, epoch, logs=None):
        """Reset the learning rate history for this epoch."""

        self.trainer.epoch_rates = []

    def on_epoch_end(self, epoch, logs=None):
        """Record the completed epoch."""

        model = self.trainer
        rates = model.epoch_rates
        model.epoch_records.append({
            'epoch'                : epoch + 1,
            'update_start'         : model.optimizer_steps - len(rates) + 1,
            'update_end'           : model.optimizer_steps,
            'updates'              : len(rates),
            'partial_epoch'        : len(rates) < model.steps_per_epoch,
            'lr_start'             : rates[0],
            'lr_end'               : rates[-1],
            'lr_min'               : min(rates),
            'lr_max'               : max(rates),
            'loss'                 : logs['loss'],
            'inner_valid_auroc'    : logs.get('inner_valid_auc'),
            'inner_valid_log_loss' : logs.get('inner_valid_logloss')})


class BudgetTabNetClassifier(TabNetClassifier):
    """Stop training at the exact update budget."""

    def _construct_loaders(self, X_train, y_train, eval_set):
        """Set the schedule length using the actual number of batches."""

        train_loader, valid_loaders = super()._construct_loaders(X_train, y_train, eval_set)
        self.steps_per_epoch = len(train_loader)

        self.total_updates = self.steps_per_epoch * self.max_epochs
        if self.update_budget is not None:
            self.total_updates = self.update_budget
        if self.steps_per_epoch < 1 or self.total_updates < 1:
            raise ValueError('TabNet requires at least one training batch and one update.')

        self.max_epochs = math.ceil(self.total_updates / self.steps_per_epoch)
        self.scheduler_params['total_steps'] = self.total_updates

        return train_loader, valid_loaders

    def _set_optimizer(self):
        """Register an optimizer step hook."""

        super()._set_optimizer()
        self._optimizer.register_step_pre_hook(self.record_update)

    def record_update(self, optimizer, args, kwargs):
        """Track the applied learning rate and update count."""

        self.epoch_rates.append(optimizer.param_groups[0]['lr'])
        self.optimizer_steps += 1

    def _train_epoch(self, train_loader):
        """Stop partway through the final epoch when necessary."""

        remaining = self.total_updates - self.optimizer_steps
        super()._train_epoch(islice(train_loader, remaining))

    def stack_batches(self, list_y_true, list_y_score):
        """Keep validation probabilities for each epoch."""

        y_true, probabilities = super().stack_batches(list_y_true, list_y_score)
        self.inner_valid_probabilities = probabilities

        return y_true, probabilities


def planned_updates(config, rows, epochs, updates):
    """Compute the update count under the loader batch policy."""

    if updates is not None:
        return updates

    training = config['train_params']
    batch_size = min(training['batch_size'], rows)
    batches, remaining = divmod(rows, batch_size)
    if remaining and not training.get('drop_last', True):
        batches += 1

    return batches * epochs


def fit_tabnet(config, preprocessor, X, y, seed, epochs, inner_valid=None, updates=None):
    """Fit a new TabNet for a fixed duration or update count."""

    params = copy.deepcopy(config['model_params'])
    params.update(seed=seed, cat_idxs=preprocessor.cat_idxs, cat_dims=preprocessor.cat_dims)
    for key in ('optimizer_fn', 'scheduler_fn'):
        module, name = params[key].rsplit('.', 1)
        params[key] = getattr(importlib.import_module(module), name)

    training = config['train_params'].copy()
    training.update(max_epochs=epochs, patience=0, batch_size=min(training['batch_size'], len(X)),
                    compute_importance=False)
    model = BudgetTabNetClassifier(**params)
    if model.device.type != 'cuda':
        raise RuntimeError('CUDA is required for TabNet training.')
    model.update_budget = updates
    model.optimizer_steps = 0
    model.epoch_records = []

    evaluation = {}
    if inner_valid is not None:
        X_inner_valid, y_inner_valid = inner_valid
        evaluation = {
            'eval_set'    : [(X_inner_valid.to_numpy(), y_inner_valid)],
            'eval_name'   : ['inner_valid'],
            'eval_metric' : ['auc', 'logloss']}

    model.fit(X_train=X.to_numpy(), y_train=y, callbacks=[EpochLog()], **training, **evaluation)

    scheduler_callback = next(
        callback for callback in model._callback_container.callbacks
        if isinstance(callback, LRSchedulerCallback)
    )
    scheduler = scheduler_callback.scheduler
    if model.optimizer_steps != model.total_updates or scheduler.last_epoch != model.total_updates:
        raise RuntimeError(
            f'TabNet expected {model.total_updates} updates, but completed '
            f'{model.optimizer_steps} optimizer steps and {scheduler.last_epoch} scheduler steps.')

    scheduler_params = model.scheduler_params.copy()
    scheduler_params['is_batch_level'] = scheduler_callback.is_batch_level
    details = {
        'requested_epochs'     : epochs if updates is None else None,
        'optimizer_steps'      : model.optimizer_steps,
        'scheduler_steps'      : scheduler.last_epoch,
        'total_steps'          : model.total_updates,
        'steps_per_epoch'      : model.steps_per_epoch,
        'completed_epochs'     : model.optimizer_steps // model.steps_per_epoch,
        'partial_epoch'        : model.optimizer_steps % model.steps_per_epoch != 0,
        'effective_batch_size' : model.batch_size,
        'drop_last'            : model.drop_last,
        'weights'              : training['weights'],
        'scheduler'            : type(scheduler).__name__,
        'scheduler_params'     : scheduler_params }

    return model, details
