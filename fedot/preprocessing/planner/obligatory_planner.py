import torch
from typing import Dict, List, Optional, Sequence

from fedot.core.backend.backend import Backend
from fedot.core.data.common.types import ArrayType, IndexType
from fedot.core.data.common.enums import StateEnum
from fedot.preprocessing.tools.preprocessor_types import (PreprocessingStep,
                                                          PreprocessingStepEnum, EmbeddingMethodEnum,
                                                          EncodingMethodEnum)
from fedot.core.data.tensor_data.tools import get_idx_from_features_names, convert_idx_to_list
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.preprocessing.data_types import CATEGORICAL_MAX_UNIQUE_TH
from fedot.preprocessing.planner.planner import PreprocessingPlan
from fedot.preprocessing.planner.auto_create_step import auto_encoding_steps


def get_embedding_steps(parameters: Optional[Sequence[Dict]],
                        features_names: Optional[Sequence[str]] = None,
                        feature_type: Optional[DataTypesEnum] = None) -> PreprocessingStep:
    """Build embedding preprocessing steps from embedding strategy config.

    Args:
        parameters: List of embedding configuration dictionaries. Each item may
            contain method and model parameters plus `features_idx`.
        features_names: Optional feature names for name-to-index conversion.
        feature_type: Input data type; embedding is skipped for time series.

    Returns:
        List of embedding preprocessing steps, or `None` if no embedding should
        be applied.
    """
    if feature_type == DataTypesEnum.ts:
        return None

    if parameters is None:
        return None

    features_idx_detected = all(
        param.get("features_idx") is not None for param in parameters)
    if not features_idx_detected or features_idx_detected is None:
        raise ValueError("Features indexes is required for embedding strategy")

    steps = []
    for param in parameters:
        DEFAULT_PARAMS = {
            "method": EmbeddingMethodEnum.transformer,
            "model_name": "all-distilroberta-v1",
            "batch_size": 32,
            "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            "state": StateEnum.FIT
        }
        params = {**DEFAULT_PARAMS, **param}

        features_idx = get_idx_from_features_names(
            params["features_idx"], features_names)
        features_idx = convert_idx_to_list(features_idx)

        if "model_hash" in params.keys():
            params["state"] = StateEnum.PREDICT

        step = PreprocessingStep(
            step=PreprocessingStepEnum.embedding,
            method=params["method"],
            features_idx=features_idx,
            state=params["state"],
            step_args={
                "model_name": params["model_name"],
                "batch_size": params["batch_size"],
                "device": params["device"]
            }
        )
        steps.append(step)

    return steps


def force_categorical_determination(table: ArrayType, detect_numeric_codes: bool = True) -> IndexType:
    """
    Detect categorical feature columns of a training table.

    A column is treated as categorical if:
    1. it contains non-numeric strings, or
    2. ``detect_numeric_codes`` is set and all its non-missing values are numbers
       with ``2 < n_unique < CATEGORICAL_MAX_UNIQUE_TH``.

    The numeric rule ignores the storage dtype, so a column is classified the
    same way in a numeric matrix and in an object matrix of a mixed table.

    Missing values (None, np.nan, pd.NA, etc.) do not make a column categorical.

    Args:
        table: Feature matrix where columns are inspected independently.
        detect_numeric_codes: Whether low-cardinality numeric columns are
            categorical. Disabled when the user declares categorical columns.

    Returns:
        List of detected categorical column indices.
    """
    pd_backend = Backend().pd

    categorical_ids = []

    for column_id, column in enumerate(table.T):
        series = pd_backend.Series(column)

        numeric_series = pd_backend.to_numeric(series, errors="coerce")

        # Conversion keeps missing values missing, so equal counts mean every value is a number.
        is_fully_numeric = numeric_series.notna().sum() == series.notna().sum()

        if is_fully_numeric:
            unique_count = numeric_series.nunique(dropna=True)
            if detect_numeric_codes and 2 < unique_count < CATEGORICAL_MAX_UNIQUE_TH:
                categorical_ids.append(column_id)
            continue

        has_object_or_string_dtype = (
            str(series.dtype) in ("object", "string")
            or pd_backend.api.types.is_object_dtype(series)
            or pd_backend.api.types.is_string_dtype(series)
        )

        has_string_values = series.map(
            lambda x: isinstance(x, str) and x.strip().lower() not in {
                "nan", "none", "null", "na", "n/a", ""}
        ).any()

        if has_object_or_string_dtype or has_string_values:
            categorical_ids.append(column_id)

    if not categorical_ids:
        return []

    return convert_idx_to_list(categorical_ids)


def preprocess_encoding_params(params: Dict,
                               features: ArrayType,
                               features_names: Optional[Sequence[str]]
                               ) -> PreprocessingStep:
    """Normalize encoding config and convert feature selectors to indices.

    Args:
        params: Encoding parameters dictionary, or `None` for defaults.
        features: Feature matrix used to auto-detect categorical columns.
        features_names: Optional feature names for name-to-index conversion.

    Returns:
        One encoding preprocessing step, or `None` when nothing to encode.
    """
    if params is not None and not isinstance(params, Dict):
        raise ValueError(f"Unsupported parameters type: {type(params)}")

    DEFAULT_PARAMS = {
        "method": EncodingMethodEnum.label,
        "features_idx": force_categorical_determination(features),
    }

    params = {**DEFAULT_PARAMS, **(params or {})}

    if params["features_idx"] is not None:
        features_idx = get_idx_from_features_names(
            params["features_idx"],
            features_names
        )
        features_idx = convert_idx_to_list(features_idx)
    else:
        features_idx = None

    if features_idx is None:
        return None

    step = PreprocessingStep(
        step=PreprocessingStepEnum.encoding,
        method=params["method"],
        features_idx=features_idx,
    )

    return step


def get_encoding_steps(features: ArrayType,
                       parameters: Optional[Sequence[Optional[Dict]]] = None,
                       features_names: Optional[Sequence[str]] = None,
                       feature_type: Optional[DataTypesEnum] = None,
                       used_idx: Optional[Sequence[int]] = None,
                       detect_numeric_codes: bool = True) -> List[PreprocessingStep]:
    """Build encoding steps for all categorical columns not used by prior steps.

    Args:
        features: Feature matrix used for categorical detection.
        parameters: User encoding strategy configs, or `None` for default encoding.
        features_names: Optional feature names for name-to-index conversion.
        feature_type: Input data type; encoding is skipped for time series.
        used_idx: Feature indices already consumed by previous preprocessing
            stages (e.g., embedding/custom handlers).
        detect_numeric_codes: Whether low-cardinality numeric columns are
            detected as categorical.

    Returns:
        List of encoding steps (possibly containing `None` placeholders), or
        `None` for unsupported data types.
    """
    if feature_type == DataTypesEnum.ts:
        return None

    encoding_parameters = () if parameters is None else tuple(parameters)
    consumed_idx = list(used_idx) if used_idx is not None else []

    if len(encoding_parameters) > 1:
        features_idx_detected = all(
            param.get("features_idx") is not None
            for param in encoding_parameters
            if param is not None
        )
        if not features_idx_detected or features_idx_detected is None:
            raise ValueError(
                "More than one encoding step should have features_idx parameter")

    cat_idx = force_categorical_determination(features, detect_numeric_codes)
    steps = []
    for param in encoding_parameters:
        remainder_idx = tuple(idx for idx in cat_idx if idx not in consumed_idx)

        DEFAULT_PARAMS = {
            "method": EncodingMethodEnum.label,
            "features_idx": remainder_idx
        }

        params = {**DEFAULT_PARAMS, **(param or {})}

        features_idx = get_idx_from_features_names(
            params["features_idx"],
            features_names
        )
        features_idx = convert_idx_to_list(features_idx)

        if len(features_idx) == 0:
            step = None
        else:
            step = PreprocessingStep(
                step=PreprocessingStepEnum.encoding,
                method=params["method"],
                features_idx=features_idx,
            )
            consumed_idx.extend(features_idx)

        steps.append(step)

    remainder_idx = tuple(idx for idx in cat_idx if idx not in consumed_idx)
    auto_steps = auto_encoding_steps(features, remainder_idx)
    if len(auto_steps) > 0:
        steps.extend(auto_steps)
        for step in auto_steps:
            consumed_idx.extend(step.features_idx)

    return steps


def target_has_strings(target) -> bool:
    """Check whether target array contains string labels.

    Args:
        target: Target array/tensor to inspect.

    Returns:
        `True` when target includes string-like values; otherwise `False`.
    """

    xp = Backend().xp

    if xp.issubdtype(target.dtype, xp.number):
        return False

    if xp.issubdtype(target.dtype, xp.str_) or xp.issubdtype(target.dtype, xp.bytes_):
        return True

    if target.dtype == object:
        try:
            iterable = target.ravel()
        except Exception:
            iterable = xp.asnumpy(target).ravel()

        return any(isinstance(x, str) for x in iterable)

    return False


def get_target_encoding_step(target):
    """Create target label-encoding step when target is string-based.

    Args:
        target: Target array/tensor for task.

    Returns:
        Target encoding preprocessing step, or `None` when target is already
        numeric or absent.
    """
    if target is None:
        return None

    if target_has_strings(target):
        step = PreprocessingStep(
            step=PreprocessingStepEnum.target_encoding,
            method=EncodingMethodEnum.label,
            features_idx=[0],
            state=StateEnum.FIT
        )

    else:
        step = None
    return step


def get_constant_idx(features, steps):
    """Get feature indices untouched by provided preprocessing steps.

    Args:
        features: Feature matrix used to derive full feature index range.
        steps: One step dict or list of step dicts with `features_idx`.

    Returns:
        Array of feature indices not present in `steps`.
    """
    xp = Backend().xp

    changeable_idx = []

    if isinstance(steps, List):
        for step in steps:
            changeable_idx.extend(step["features_idx"])
    else:
        changeable_idx = steps["features_idx"]

    constant_idx = xp.setdiff1d(range(features.shape[1]), changeable_idx)

    return constant_idx


def check_idx(steps: List[PreprocessingStep], new_steps: List[PreprocessingStep]):
    """Validate uniqueness of feature indices between step groups.

    Args:
        steps: Existing preprocessing steps.
        new_steps: Candidate steps to append.

    Returns:
        `None`.

    Raises:
        ValueError: If any feature index is reused across steps.
    """
    old_idx = tuple(idx for step in steps for idx in step.features_idx)

    new_idx = set()
    for step in new_steps:
        if new_idx.intersection(step.features_idx):
            raise ValueError("Features idx should be unique")
        new_idx.update(step.features_idx)

    if new_idx.intersection(old_idx):
        raise ValueError("Features idx should be unique")


def add_steps(steps: List[PreprocessingStep], new_steps: List[PreprocessingStep]):
    """Append validated non-empty steps to the current step list.

    Args:
        steps: Existing preprocessing step list.
        new_steps: New steps to append (`None` and empty items are ignored).

    Returns:
        Updated list of preprocessing steps.
    """
    if new_steps is None:
        return steps

    new_steps = [step for step in new_steps if step is not None]
    if len(new_steps) == 0:
        return steps

    if (steps is None) or len(steps) == 0:
        return new_steps

    check_idx(steps, new_steps)

    steps.extend(new_steps)
    return steps


def get_custom_steps(parameters: Optional[Sequence[Dict]],
                     features_names: Optional[Sequence[str]] = None) -> List[PreprocessingStep]:
    """Build custom preprocessing steps from user-defined strategy.

    Args:
        parameters: List of custom strategy dictionaries with method, feature
            selector, and implementation class.
        features_names: Optional feature names for name-to-index conversion.

    Returns:
        List of custom preprocessing steps, or `None` if no custom strategy is
        provided.
    """
    if parameters is None:
        return None

    steps = []
    for param in parameters:
        features_idx = param.get("features_idx")
        if features_idx is None:
            raise ValueError(
                "Features indexes is required for custom strategy")

        features_idx = get_idx_from_features_names(
            features_idx, features_names)
        features_idx = convert_idx_to_list(features_idx)

        step = PreprocessingStep(PreprocessingStepEnum.custom,
                                 param['method'],
                                 features_idx,
                                 param['implementation'])
        if param['step_args'] is not None:
            step.step_args = param['step_args']
        steps.append(step)
    return steps


def build_obligatory_plan(features: ArrayType,
                          target: ArrayType,
                          params: dict) -> PreprocessingPlan:
    """Build obligatory preprocessing plan from all mandatory strategies.

    The plan is composed in order: custom steps, embedding steps, encoding
    steps, and optional target encoding inserted to the beginning.

    Args:
        features: Input feature matrix.
        target: Target array/tensor.
        params: Unified preprocessing config with strategy sections and metadata
            (`custom_strategy`, `embedding_strategy`, `encoding_strategy`,
            `features_names`, `data_type`, `categorical_idx`). A declared
            `categorical_idx` (including `[]`) disables detection of
            low-cardinality numeric columns as categorical.

    Returns:
        Fully assembled obligatory preprocessing plan.
    """
    obligatory_plan = PreprocessingPlan()

    steps = []

    custom_steps = get_custom_steps(
        params['custom_strategy'], params['features_names'])
    steps = add_steps(steps, custom_steps)

    embedding_steps = get_embedding_steps(
        params['embedding_strategy'],
        params['features_names'],
        params['data_type'])
    steps = add_steps(steps, embedding_steps)

    used_idx = tuple(idx for step in steps for idx in step.features_idx)
    encoding_steps = get_encoding_steps(
        features,
        params['encoding_strategy'],
        params['features_names'],
        params['data_type'],
        used_idx,
        detect_numeric_codes=params['categorical_idx'] is None,
    )
    steps = add_steps(steps, encoding_steps)

    target_enc_step = get_target_encoding_step(target)
    if target_enc_step is not None:
        steps.insert(0, target_enc_step)

    obligatory_plan.add_step(steps)
    return obligatory_plan
