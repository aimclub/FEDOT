from fedot.core.operations.automl import AutoML
from fedot.core.operations.data_operation import DataOperation
from fedot.core.operations.extension_model import ExtensionModel
from fedot.core.operations.extension_transform import ExtensionTransform
from fedot.core.operations.model import Model
from fedot.core.operations.operation import Operation
from fedot.core.repository.operation_types_repository import OperationTypesRepository, get_operation_type_from_id
from fedot.core.repository.optional_operations import require_dask_pca
from fedot.extensions.runtime_rules import get_extension_transform_spec, is_extension_operation_name


class OperationFactory:
    """
    Base class for determining what type of operations should be defined
    in the node. Possible operations are models (ML models with fit and predict
    methods) and data operations (e.g. scaling) with fit and transform methods

    """

    def __init__(self, operation_name):
        self.operation_name = operation_name
        self.operation_type = self._define_operation_type()

    def get_operation(self) -> Operation:
        """
        Factory method returns the desired object of the 'Data_operation' or
        'Model' class which depends on model_type variable

        """

        if self.operation_type == 'model':
            operation = Model(operation_type=self.operation_name)
        elif self.operation_type == 'extension_model':
            operation = ExtensionModel(operation_type=self.operation_name)
        elif self.operation_type == 'extension_transform':
            operation = ExtensionTransform(operation_type=self.operation_name)
        elif self.operation_type == 'data_operation':
            operation = DataOperation(operation_type=self.operation_name)
        elif self.operation_type == 'automl':
            operation = AutoML(operation_type=self.operation_name)
        else:
            raise ValueError(
                f'Operation type {self.operation_type} is not supported')

        return operation

    @property
    def operation_type_name(self):
        return self.operation_type

    def _define_operation_type(self) -> str:
        """
        The method determines what type of operations is set for this node

        :return : operations type 'model', 'automl' or 'data_operation'
        """

        operation_name = get_operation_type_from_id(self.operation_name)
        if operation_name == 'dask_pca':
            require_dask_pca()

        operations_repo = OperationTypesRepository('data_operation')
        operations = operations_repo.operations
        if 'automl' in OperationTypesRepository.get_available_repositories():
            automl_repo = OperationTypesRepository('automl')
            models_automl = automl_repo.operations
        else:
            models_automl = []

        if any(operation_name == model.id for model in operations):
            operation_type = 'data_operation'
        elif any(operation_name == model.id for model in models_automl):
            operation_type = 'automl'
        elif get_extension_transform_spec(operation_name) is not None:
            operation_type = 'extension_transform'
        elif is_extension_operation_name(operation_name):
            operation_type = 'extension_model'
        else:
            operation_type = 'model'
        return operation_type
