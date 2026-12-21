import torch

from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.repository.tasks import TaskTypesEnum


def model_fit_target(data: TensorData) -> torch.Tensor:
    """Target passed to a model library at fit time.

    A single target column ``(N, 1)`` becomes ``(N,)``, so every single-target model is fitted on, and predicts,
    the same 1D shape. Multi-output targets keep ``(N, T)``; for classification each target must have the same
    number of classes, because per-target probabilities are stacked into one ``(N, T, C)`` tensor.
    """
    target = data.target
    if target.ndim == 2 and target.shape[1] == 1:
        return target.reshape(-1)
    if target.ndim == 2 and data.task.task_type is TaskTypesEnum.classification:
        classes_per_target = [torch.unique(column).numel() for column in target.T]
        if len(set(classes_per_target)) > 1:
            raise ValueError('Multi-output classification requires the same number of classes in every target, '
                             f'got {classes_per_target}')
    return target
