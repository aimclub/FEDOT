from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.oof.oof_rules import get_oof_model_levels


def test_model_levels_ignore_transforms_and_visit_shared_models_once():
    first = PipelineNode('logit', nodes_from=[PipelineNode('scaling')])
    second = PipelineNode('dt', nodes_from=[PipelineNode('scaling', nodes_from=[first])])
    other_second = PipelineNode('rf', nodes_from=[first])
    root = PipelineNode('logit', nodes_from=[second, other_second])

    levels = get_oof_model_levels(root)

    assert levels == {
        first: 1, second: 2, other_second: 2, root: 3,
    }


def test_primary_models_are_on_the_first_level():
    node = PipelineNode('logit')

    levels = get_oof_model_levels(node)

    assert levels == {node: 1}
