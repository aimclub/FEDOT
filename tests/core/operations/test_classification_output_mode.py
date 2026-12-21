from marshmallow import ValidationError
import pytest
import torch

from fedot.core.operations.strategies.base import EvaluationStrategy

BINARY = torch.tensor([[.8, .2], [.3, .7]])
MULTICLASS = torch.tensor([[.6, .3, .1], [.1, .2, .7]])
LABELS = torch.tensor([0, 1])


def output(mode, probabilities, n_classes):
    strategy = EvaluationStrategy('rf')
    strategy.output_mode = mode

    def fail():
        raise AssertionError('labels are not requested')
    predict_labels = (lambda: LABELS) if mode == 'labels' else fail
    return strategy._classification_output(predict_labels, lambda: probabilities, n_classes)


@pytest.mark.parametrize('mode, probabilities, expected', [
    ('labels', BINARY, LABELS),
    ('probs', BINARY, BINARY[:, 1]),
    ('default', BINARY, BINARY[:, 1]),
    (False, BINARY, BINARY[:, 1]),
    ('full_probs', BINARY, BINARY),
    ('probs', MULTICLASS, MULTICLASS),
    ('full_probs', MULTICLASS, MULTICLASS),
    # Multi-output probabilities keep the target axis; only the class axis is reduced.
    ('probs', torch.stack((BINARY, BINARY), dim=1), torch.stack((BINARY, BINARY), dim=1)[..., 1]),
])
def test_output_mode_selects_labels_or_probabilities(mode, probabilities, expected):
    assert torch.equal(output(mode, probabilities, probabilities.shape[-1]), expected)


def test_single_class_model_has_labels_but_no_probabilities():
    assert torch.equal(output('labels', BINARY[:, :1], 1), LABELS)
    with pytest.raises(ValueError, match='only 1 target class'):
        output('probs', BINARY[:, :1], 1)


def test_unknown_output_mode_is_rejected():
    with pytest.raises(ValidationError, match='not supported'):
        output('scores', BINARY, 2)
