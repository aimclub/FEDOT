from fedot.core.composer.gp_composer.specific_operators import add_resample_mutation
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from fedot.core.pipelines.pipeline_composer_requirements import PipelineComposerRequirements


def _pipeline():
    return PipelineBuilder().add_node('scaling').add_node('logit').build()


def test_add_resample_mutation_inserts_resample_when_allowed():
    operations = ['scaling', 'logit', 'resample']
    requirements = PipelineComposerRequirements(primary=operations, secondary=operations)

    mutated = add_resample_mutation(_pipeline(), requirements=requirements)

    assert [str(node) for node in mutated.primary_nodes] == ['resample']
    assert mutated.depth == 3


def test_add_resample_mutation_keeps_pipeline_when_resample_is_not_allowed():
    operations = ['scaling', 'logit']
    requirements = PipelineComposerRequirements(primary=operations, secondary=operations)

    mutated = add_resample_mutation(_pipeline(), requirements=requirements)

    assert 'resample' not in {str(node) for node in mutated.nodes}
    assert [str(node) for node in mutated.primary_nodes] == ['scaling']
