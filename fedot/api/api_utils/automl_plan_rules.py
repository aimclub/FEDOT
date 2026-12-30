"""Data profile and a rule-based planner: the baseline that a learned meta-learner has to beat.

The rules restate one study (12 AutoML Benchmark datasets with 80k-880k rows, 12-minute search,
one seed). Each rule picks the best plan observed there, so they are fitted to these datasets and
serve as a transparent starting point, not as tuned defaults:

- full data stay best for binary classification (Higgs, airlines, albert, porto-seguro) and below
  about 250k rows (Allstate, black_friday, MiniBooNE, Diabetes130US);
- elsewhere the full-data search completes only 3-4 generations, and a search on 20k random rows
  followed by a final fit on 80k rows is better (covertype, Yolanda, nyc-taxi);
- a heavy regression tail with rare repeated values is predictable signal, and leverage sampling keeps
  it for the search and the final fit (Buzz); with a frequent modal value the tail behaved as noise
  (nyc-taxi), and random rows were better.
"""
from typing import Optional

import numpy as np

from fedot.api.automl_plan import AutoMLPlan, DataProfile, SamplingPlan
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.repository.tasks import TaskTypesEnum

SAMPLING_MIN_ROWS = 250_000
SEARCH_ROWS = 20_000
FINAL_ROWS = 80_000
HEAVY_TAIL_OUTLIER_RATIO = 5.0
HEAVY_TAIL_SKEW = 5.0
NOISY_TAIL_MODE_SHARE = 0.1


def profile_data(data: TensorData, task_type: TaskTypesEnum) -> DataProfile:
    target = data.target.detach().cpu().numpy().reshape(-1)
    rows, features = len(data.features), int(np.prod(data.features.shape[1:]))
    if task_type is TaskTypesEnum.classification:
        _, counts = np.unique(target, return_counts=True)
        return DataProfile(task=task_type.value, rows=rows, features=features, classes=len(counts),
                           minority_share=float(counts.min() / counts.sum()))
    if task_type is not TaskTypesEnum.regression:
        return DataProfile(task=task_type.value, rows=rows, features=features)
    target = target.astype(float)
    deviation = np.abs(target - np.median(target))
    quantile = float(np.quantile(deviation, 0.999))
    _, counts = np.unique(target, return_counts=True)
    return DataProfile(
        task=task_type.value, rows=rows, features=features,
        target_outlier_ratio=float(deviation.max() / quantile) if quantile > 0 else None,
        target_skew=float(((target - target.mean()) ** 3).mean() / (target.std() ** 3 + 1e-12)),
        target_mode_share=float(counts.max() / len(target)))


def _predictable_heavy_tail(profile: DataProfile) -> bool:
    return (profile.target_outlier_ratio is not None
            and profile.target_outlier_ratio >= HEAVY_TAIL_OUTLIER_RATIO
            and abs(profile.target_skew) >= HEAVY_TAIL_SKEW
            and profile.target_mode_share < NOISY_TAIL_MODE_SHARE)


def suggest_plan(profile: DataProfile) -> AutoMLPlan:
    """Rule-based planner: a :data:`~fedot.api.automl_plan.Planner` for ``Fedot(automl_plan=...)``."""
    sampling: Optional[SamplingPlan] = None
    binary = profile.task == TaskTypesEnum.classification.value and profile.classes == 2
    tabular_task = profile.task in (TaskTypesEnum.classification.value, TaskTypesEnum.regression.value)
    if tabular_task and profile.rows >= SAMPLING_MIN_ROWS and not binary:
        if profile.task == TaskTypesEnum.regression.value and _predictable_heavy_tail(profile):
            sampling = SamplingPlan(strategy='leverage_subset', rows=SEARCH_ROWS)
        else:
            sampling = SamplingPlan(strategy='random', rows=SEARCH_ROWS, final_rows=FINAL_ROWS)
    return AutoMLPlan(sampling=sampling, source='rules')
