from typing import Optional

from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.strategies.base import EvaluationStrategy
from fedot.core.operations.strategies.data_operations.optional_config import build_optional_strategy_from_node_params
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.preprocessing.service.optional_service import OptionalService
from fedot.preprocessing.service.tensor_optional_runtime import (
    get_optional_runtime_spec_for_tensor_data,
)


class OptionalPreprocessingStrategy(EvaluationStrategy):
    """TensorData strategy that fits and applies optional preprocessing services.

    Unlike :class:`PreprocessingDataOperationStrategy`, this strategy works with
    ``TensorData`` end-to-end and stores a fitted :class:`OptionalService`
    as the node operation. Runtime service selection (tabular/TS) happens in
    ``fit`` via ``get_optional_runtime_spec_for_tensor_data``.

    Expected params:
        - ``strategy``: full OptionalService strategy override (validated);
        - ``auto``: when ``True`` (default), unset ``<step>_method`` knobs follow
          ``OptionalStepSpec.flat_auto_default`` from handler mappings; when
          ``False``, unset methods are skipped;
        - ``<step>_method`` for flat optional steps (imputation, scaling,
          filtering, ...): ``auto|none`` or honest method names from handler
          mapping; omit or ``none`` to skip a step;
        - ``use_cache``: whether the optional service should use cache
          (default ``True``).

    All entry paths are normalized into a validated :class:`OptionalStrategySpec`.

    Invariant:
        ``predict_for_fit`` applies the same fitted statistics as ``predict``;
        the only difference is that row-deleting imputation removes incomplete
        rows from the training sample, while inference batches keep every row.
    """

    def __init__(self, operation_type: str, params: Optional[OperationParameters] = None):
        super().__init__(operation_type, params)

    def fit(self, train_data: TensorData) -> OptionalService:
        runtime_spec = get_optional_runtime_spec_for_tensor_data(train_data)
        strategy = build_optional_strategy_from_node_params(train_data, self.params_for_fit)

        use_cache = bool(self.params_for_fit.get('use_cache', True))
        service = runtime_spec.service_cls(use_cache=use_cache)
        return service.fit(train_data, strategy)

    def predict(self, trained_operation: OptionalService, predict_data: TensorData) -> TensorData:
        return trained_operation.predict(predict_data)

    def predict_for_fit(self, trained_operation: OptionalService, predict_data: TensorData) -> TensorData:
        # Same handlers as ``predict``; only training rows may be removed (row-deleting imputation).
        return trained_operation.predict(predict_data, for_fit=True)
