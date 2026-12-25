"""Process-local H155 experiment for fresh sequential AMLB workers."""
from copy import copy
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np


_ORIGINALS = []
_INSTALLED = None
CONTROLLED = frozenset(('num_leaves', 'num_leaf', 'max_leaves', 'learning_rate', 'eta',
                        'shrinkage_rate', 'n_estimators', 'num_iterations', 'num_boost_round',
                        'bagging_freq', 'subsample_freq', 'subsample'))


def eligible(params):
    return (not CONTROLLED.intersection(params) and params.get('use_eval_set') is True
            and params.get('bagging_fraction') == .85 and params.get('early_stopping_rounds') == 30
            and params.get('boosting_type') == 'gbdt')


def adaptive(strategy, train, fit, params, k, event):
    from fedot.api.experimental.adaptive_lightgbm import _pilot, leaf_limit, proposed_rate, should_compare
    from fedot.core.operations.operation_parameters import OperationParameters
    n = len(train.idx)
    leaves, proposed = leaf_limit(n), proposed_rate(n, k)
    budget = min(float(params.get('fit_time_limit') or 324.), 324.)
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError('Invalid native allowance')
    deadline = time.monotonic() + budget
    event.update(budget=budget, caps=[])

    def invoke(rate, rounds=None):
        local = copy(strategy)
        options = dict(params, num_leaves=leaves, bagging_freq=1, bagging_fraction=.85,
                       learning_rate=rate, use_eval_set=rounds is None,
                       n_estimators=100 if rounds is None else rounds)
        # All fits belong to this node's single original pipeline allowance.
        slots = 1 if rounds is not None else (3 if rate == .1 and proposed != .1 else 2)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('No node budget left for H106')
        cap = min(81. if k >= 100 else 324., remaining/slots)
        event['caps'].append(cap)
        options['fit_time_limit'] = cap
        local.params_for_fit = OperationParameters(**options)
        return fit(local, train)

    def pilot(rate):
        return _pilot(invoke(rate).model, rate, k)

    pilots = [pilot(.1)]
    if should_compare(proposed, pilots[0].rounds):
        pilots.append(pilot(proposed))
    selected = min(pilots, key=lambda p: p.loss)
    final = invoke(selected.rate, selected.rounds)
    actual = final.model.booster_.current_iteration()
    if final.model.evals_result_ or not 1 <= actual <= selected.rounds:
        raise RuntimeError('Unexpected H106 refit horizon')
    final.h106_selected_ = (leaves, selected.rate, actual)
    event.update(leaves=leaves, pilots=[asdict(p) for p in pilots], rate=selected.rate,
                 horizon=selected.rounds, rounds=actual)
    return final


def install(folder, enabled):
    from fedot.api.main import Fedot
    from fedot.core.composer.gp_composer.gp_composer import GPComposer
    from fedot.core.operations.evaluation.boostings import BoostingStrategy
    from fedot.core.operations.evaluation.operation_implementations.models.boostings_implementations import (
        check_eval_set_condition,
    )
    global _INSTALLED
    key = Path(folder).resolve(), enabled
    if _INSTALLED == key:
        return
    if _INSTALLED is not None or not key[0].is_dir() or type(enabled) is not bool:
        raise RuntimeError('Expected one isolated worker and a fresh evidence directory')
    dest = key[0]/'operations.jsonl'

    def write(status, **fields):
        with dest.open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(status=status, candidate=enabled, **fields), allow_nan=False)+'\n')

    fit = BoostingStrategy.fit
    compose = GPComposer.compose_pipeline
    api_fit = Fedot.fit

    def observe(strategy, train_data):
        if strategy.operation_type != 'lgbm':
            return fit(strategy, train_data)
        params = strategy.params_for_fit.to_dict()
        start = time.monotonic()
        n = len(train_data.idx)
        target = np.asarray(train_data.target)
        k = len(np.unique(target)) if target.size == n else 0
        default = eligible(params) and k >= 2
        event = dict(n=n, k=k, default=default, active=False)
        try:
            if enabled and default and check_eval_set_condition(train_data, strategy.params_for_fit):
                event['active'] = True
                result = adaptive(strategy, train_data, fit, params, k, event)
            else:
                result = fit(strategy, train_data)
        except Exception as exc:
            write('failed', error=type(exc).__name__, **event)
            raise
        write('complete', seconds=time.monotonic()-start, **event)
        return result

    def composition(self, *args, **kwargs):
        write('compose_start')
        result = compose(self, *args, **kwargs)
        write('compose_end')
        return result

    def train(self, *args, **kwargs):
        start = time.monotonic()
        write('fit_start')
        result = api_fit(self, *args, **kwargs)
        nodes = self.current_pipeline.nodes
        write('fit_end', seconds=time.monotonic()-start,
              operations=[node.operation.operation_type for node in nodes],
              selected=[node.fitted_operation.h106_selected_ for node in nodes
                        if hasattr(node.fitted_operation, 'h106_selected_')])
        return result

    for cls, attr, func in ((BoostingStrategy, 'fit', observe), (GPComposer, 'compose_pipeline', composition),
                            (Fedot, 'fit', train)):
        _ORIGINALS.append((cls, attr, getattr(cls, attr)))
        setattr(cls, attr, func)
    _INSTALLED = key
    write('installed')


def uninstall_for_test():
    global _INSTALLED
    while _ORIGINALS:
        cls, attr, original = _ORIGINALS.pop()
        setattr(cls, attr, original)
    _INSTALLED = None
