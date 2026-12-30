"""Categorical source selectors should agree across supported input formats."""
import numpy as np
import pandas as pd
import pytest

from fedot import create_data


@pytest.mark.parametrize('source', ['csv', 'dataframe', 'numpy'])
def test_categorical_selector_survives_target_extraction(source, tmp_path):
    frame = pd.DataFrame({'kind': ['a', 'b', 'a', 'c'], 'price': [3., 1., 5., 4.], 'size': [0.2, 0.3, 0.4, 0.5]})
    data, selector, target = frame, ['kind'], 'price'
    if source == 'csv':
        data = str(tmp_path / 'categories.csv')
        frame.to_csv(data, index=False)
    elif source == 'numpy':
        data, selector, target = frame.to_numpy(), [0], 1

    train = create_data(data, target=target, task='regression', categorical_idx=selector, use_cache=False)
    assert list(train.categorical_idx) == [0]
    np.testing.assert_array_equal(train.target.reshape(-1), frame.price)
    np.testing.assert_allclose(train.features[:, 1], frame['size'])
    np.testing.assert_array_equal(train.categorical_features.reshape(-1), frame.kind)
