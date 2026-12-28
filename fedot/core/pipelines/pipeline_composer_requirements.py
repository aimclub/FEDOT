from dataclasses import dataclass
from datetime import timedelta
from typing import Optional, Sequence

from golem.core.optimisers.optimization_parameters import GraphRequirements

from fedot.core.pipelines.schemas import validate_cv_folds
from fedot.core.pipelines.pipeline_composer_requirements_rules import (
    PipelineEvaluationMode,
    resolve_pipeline_evaluation_mode,
)


@dataclass
class PipelineComposerRequirements(GraphRequirements):
    """Defines requirements on final Pipelines and data validation options.

    Restrictions on Pipelines:
    :param primary: available graph operation/content types
    :param secondary: available graph operation/content types

    Model validation options:
    :param cv_folds: number of cross-validation folds
    :param evaluation_mode: candidate evaluation mode (data split or out-of-fold)
    :param random_seed: seed of the validation split (hold-out, CV and OOF folds)
    :param evaluation_time_constraint: limit on the whole evaluation of one candidate (all folds)
    """

    primary: Sequence[str] = tuple()
    secondary: Sequence[str] = tuple()
    cv_folds: Optional[int] = None
    evaluation_mode: PipelineEvaluationMode = PipelineEvaluationMode.default
    random_seed: int = 42
    evaluation_time_constraint: Optional[timedelta] = None

    def __post_init__(self):
        super().__post_init__()
        validate_cv_folds(self.cv_folds)
        self.evaluation_mode = resolve_pipeline_evaluation_mode(self.evaluation_mode)
