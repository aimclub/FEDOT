import json
from dataclasses import replace

import pytest

from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from fedot.core.pipelines.template import PipelineTemplate
from tests.core.operations.test_tabular_preprocessing_tensordata import data


def legacy_template_with_encoder(encoder: str) -> dict:
    """Structure saved before encoding moved to obligatory preprocessing: encoder -> scaling -> rf."""
    template = json.loads(PipelineBuilder().add_node('scaling').add_node('rf').build().save()[0])
    scaling = next(node for node in template['nodes'] if node['operation_type'] == 'scaling')
    encoder_id = 1 + max(node['operation_id'] for node in template['nodes'])
    scaling['nodes_from'] = [encoder_id]
    template['nodes'].append({'operation_id': encoder_id, 'operation_type': encoder, 'operation_name': None,
                              'custom_params': {}, 'params': {}, 'nodes_from': [],
                              'fitted_operation_path': None, 'rating': None})
    return template


@pytest.mark.parametrize('encoder', ['one_hot_encoding', 'label_encoding'])
def test_saved_structure_with_removed_encoder_loads_without_it_and_fits(encoder):
    pipeline = Pipeline().load(legacy_template_with_encoder(encoder))

    assert [node.name for node in pipeline.nodes] == ['rf', 'scaling']
    assert pipeline.nodes[1].is_primary
    source = data()
    pipeline.fit(source)
    assert pipeline.predict(replace(source, target=None)).predict.shape == (4,)


def test_fitted_pipeline_with_removed_encoder_is_rejected_on_load():
    template = legacy_template_with_encoder('one_hot_encoding')

    with pytest.raises(ValueError, match='refit'):
        PipelineTemplate(Pipeline()).import_pipeline(template, dict_fitted_operations={})


def test_tabular_simple_imputation_fails_with_migration_hint():
    pipeline = PipelineBuilder().add_node('simple_imputation').add_node('rf').build()

    with pytest.raises(ValueError, match='optional_preprocessing'):
        pipeline.fit(data())
