import json
from typing import Sequence

import numpy as np
import pandas as pd
import pytest
import torch

from fedot.core.backend.backend import Backend
from fedot.core.data.tensor_data.tensor_data_creator import TensorDataCreator
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.data.prepared_data.prepared_data import PreparedData
from fedot.preprocessing.methods.abstract import AbstractPreprocessingHandler
from fedot.preprocessing.methods.categorical_encoding import LabelEncoder
from fedot.preprocessing.planner.obligatory_planner import force_categorical_determination, get_encoding_steps
from fedot.preprocessing.tools.preprocessor_types import EncodingMethodEnum, EmbeddingMethodEnum


CODES = pd.DataFrame({'low_cardinality': np.tile(np.arange(3), 5), 'binary': np.tile(np.arange(2), 8)[:15],
                      'high_cardinality': np.arange(15)})


@pytest.mark.unit
@pytest.mark.parametrize('features, expected', [
    (CODES.to_numpy(dtype=float), [0]),
    (CODES.to_numpy(dtype=object), [0]),
    (CODES.assign(city=np.tile(['a', 'b'], 8)[:15]).to_numpy(), [0, 3]),
])
def test_low_cardinality_numeric_features_are_categorical_in_every_table(features, expected):
    """The numeric rule does not depend on the matrix dtype or on string columns next to it."""
    assert force_categorical_determination(features) == expected


@pytest.mark.unit
def test_numeric_code_detection_needs_no_repeats_and_can_be_disabled():
    features = np.array([[7.0, 'a'], [2.0, 'b'], [9.0, 'a'], [4.0, 'b']], dtype=object)

    assert force_categorical_determination(features) == [0, 1]
    assert force_categorical_determination(features, detect_numeric_codes=False) == [1]


@pytest.mark.unit
def test_auto_encoding_steps_choose_ohe_and_label():
    """Test automatic split of categorical features between OHE and label."""
    X = np.array([
        [f"unique_{i}", "A" if i % 2 == 0 else "B"]
        for i in range(12)
    ], dtype=object)

    steps = get_encoding_steps(X, parameters=None)
    methods_by_idx = {
        feature_idx: step.method
        for step in steps
        for feature_idx in step.features_idx
    }

    assert methods_by_idx[0] == EncodingMethodEnum.label
    assert methods_by_idx[1] == EncodingMethodEnum.ohe


@pytest.mark.unit
def test_auto_encoding_steps_append_only_uncovered_columns():
    """Test that automatic encoding is created only for uncovered categorical features."""
    X = np.array([
        [f"unique_{i}", "A" if i % 2 == 0 else "B"]
        for i in range(12)
    ], dtype=object)
    encoding_strategy = [{
        "method": EncodingMethodEnum.label,
        "features_idx": [0],
    }]

    steps = get_encoding_steps(X, parameters=encoding_strategy)

    assert len(steps) == 2
    assert steps[0].method == EncodingMethodEnum.label
    assert steps[0].features_idx == [0]
    assert steps[1].method == EncodingMethodEnum.ohe
    assert steps[1].features_idx == [1]

    fully_covered_steps = get_encoding_steps(X, parameters=[{
        "method": EncodingMethodEnum.label,
        "features_idx": [0, 1],
    }])

    assert len(fully_covered_steps) == 1
    assert fully_covered_steps[0].features_idx == [0, 1]


@pytest.mark.unit
def test_text_features_preprocess_like_categorical():
    """Test automatic text handling without embedding strategy.

    Checks that object text columns are treated like categorical features and that
    the resulting tensor keeps two feature columns after target separation."""
    X = np.array([
        ["date wed NUMBER aug NUMBER NUMBER NUMBER NUMBER NUMBER from chris garrigues cwg",
         "in adding cream to spaghetti carbonara which has the same effect on pasta", 1],
        ["martin a posted tassos papadopoulos the greek sculptor behind",
         "i just had to jump in here as carbonara is one of my favourites to make", 2],
        ["man threatens explosion in moscow thursday august NUMBER NUMBER NUMBER NUMBER pm",
         "in adding cream to spaghetti carbonara which has the same effect on pasta", 3],
    ], dtype=object)

    td = TensorDataCreator.create(
        X,
        backend_name="cpu"
    )

    assert isinstance(td.features, torch.Tensor)
    assert td.features.shape[1] == 2


@pytest.mark.unit
def test_categorical_features_match_indices():
    """Test categorical column selection by feature name.

    Checks that the named categorical column is resolved through `features_names`,
    encoded, and the output feature tensor has the expected reduced width."""
    X = np.array([
        [1, "A", 10],
        [2, "B", 20],
        [3, "A", 30],
    ], dtype=object)
    columns = ["id", "text", "number"]

    strategy = [{
        "method": EncodingMethodEnum.label,
        "features_idx": ["text"]
    }]

    td = TensorDataCreator.create(
        X,
        backend_name="cpu",
        features_names=columns,
        encoding_strategy=strategy,
    )

    assert isinstance(td.features, torch.Tensor)
    assert td.features is not None
    assert td.features.shape[1] == 2


@pytest.mark.unit
def test_from_tensor():
    """Test TensorData creation from an input torch tensor.

    Checks default target extraction from the last column, feature shape reduction by
    one column, and placement on the requested CPU device."""
    features = torch.rand(100, 10)

    td = TensorDataCreator.create(features, backend_name="cpu",)

    assert isinstance(td, TensorData)
    assert isinstance(td.features, torch.Tensor)
    assert isinstance(td.target, torch.Tensor)
    assert td.features.shape[0] == features.shape[0]
    assert td.features.shape[1] == features.shape[1] - 1
    assert td.features.device.type == "cpu"


@pytest.mark.integration
def test_categorical_text():
    """Test combined text embedding and categorical encoding.

    Checks that two text columns become transformer embeddings, categorical columns
    are label-encoded, and the final feature width equals two embedding blocks plus
    three remaining numeric/encoded columns."""
    pytest.importorskip('sentence_transformers',
                        reason='optional transformer runtime is not installed')
    X = np.array([
        ["date wed NUMBER aug NUMBER NUMBER NUMBER NUMBER NUMBER from chris garrigues cwg",
         "in adding cream to spaghetti carbonara which has the same effect on pasta", 1, "A", "DOP", 0],
        ["martin a posted tassos papadopoulos the greek sculptor behind",
         "i just had to jump in here as carbonara is one of my favourites to make", 1, "A", "DROP", 0],
        ["man threatens explosion in moscow thursday august NUMBER NUMBER NUMBER NUMBER pm",
         "in adding cream to spaghetti carbonara which has the same effect on pasta", 3, "B", "DOP", 1],
    ], dtype=object)

    columns = ["text1", "text2", "number", "class", "subclass", "target"]

    encoding_strategy = [{
        "method": EncodingMethodEnum.label,
        "features_idx": ["class", "subclass"]
    }]

    embedding_strategy = [{
        "method": EmbeddingMethodEnum.transformer,
        "model_name": "all-distilroberta-v1",
        "batch_size": 3,
        "device": torch.device("cpu"),
        "features_idx": ["text1", "text2"]
    }]

    td = TensorDataCreator.create(
        X,
        backend_name="cpu",
        features_names=columns,
        encoding_strategy=encoding_strategy,
        embedding_strategy=embedding_strategy
    )

    assert isinstance(td.features, torch.Tensor)
    assert td.features.ndim == 2
    assert td.features.shape[1] == 768 * 2 + 3
    for source in (0, 1):
        assert list(td.idx_mapping.values()).count(source) == 768


@pytest.mark.unit
def test_label_ohe_encoding():
    """Test mixed label and one-hot categorical encoding.

    Checks that selected columns are encoded by different strategies and that the
    resulting feature tensor has the expected four columns after target extraction."""
    X = np.array([
        [100, "A", "C", 10],
        [500, "B", "D", 20],
        [100, "A", "D", 30],
    ])

    encoding_strategy = [
        {"method": EncodingMethodEnum.label,
         "features_idx": [0, 1]},
        {"method": EncodingMethodEnum.ohe,
         "features_idx": [2]}
    ]

    td = TensorDataCreator.create(
        X,
        backend_name="cpu",
        encoding_strategy=encoding_strategy,
        target_idx=3
    )

    assert isinstance(td.features, torch.Tensor)
    assert td.features.shape[1] == 4


@pytest.mark.unit
def test_encoding_torch_data():
    """Test encoding strategy on torch tensor input.

    Checks that TensorData accepts a torch tensor with categorical encoding config
    and still produces the expected feature width after default target split."""
    X = torch.rand(10, 4)

    encoding_strategy = [{
        "method": EncodingMethodEnum.label,
        "features_idx": [0, 1]
    }]

    td = TensorDataCreator.create(
        X,
        backend_name="cpu",
        encoding_strategy=encoding_strategy,
    )

    assert isinstance(td.features, torch.Tensor)
    assert td.features.shape[1] == X.shape[1] - 1


@pytest.mark.unit
def test_datetime_features():
    """Test DataFrame input with datetime feature and named target.

    Checks that datetime columns do not break TensorData creation, target is removed
    from features, and feature/target row counts remain aligned."""
    features = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=10, freq="D"),
                             "feature1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                             "target": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})

    td = TensorDataCreator.create(
        features, backend_name="cpu", target_idx="target")

    assert isinstance(td, TensorData)
    assert isinstance(td.features, torch.Tensor)
    assert td.target.shape[0] == features.shape[0]
    assert td.features.shape[0] == features.shape[0]
    assert td.features.shape[1] == features.shape[1] - 1


@pytest.mark.unit
def test_nan_rows_are_dropped_from_target():
    """Test removal of rows with missing target values.

    Checks that a `None` target entry drops the corresponding feature row so feature
    and target tensors both contain only two valid samples."""
    X = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ])
    y = np.array([1.0, None, 0.0], dtype=object)

    td = TensorDataCreator.create(
        X,
        target=y,
        backend_name="cpu"
    )

    assert td.features.shape[0] == 2
    assert td.target.shape[0] == 2


@pytest.mark.unit
def test_target_extracted_by_index():
    """Test target extraction by positional column index.

    Checks that column index 2 becomes target, remaining four columns stay as
    features, and target length matches the number of samples."""
    X = np.random.rand(20, 5)

    td = TensorDataCreator.create(
        X,
        target_idx=2,
        backend_name="cpu"
    )

    assert isinstance(td.target, torch.Tensor)
    assert td.features.shape[1] == 4
    assert td.target.shape[0] == 20


@pytest.mark.unit
def test_create_time_series():
    """Test time-series TensorData creation without default target split.

    Checks that `data_type="time_series"` preserves the original 2D feature width
    and returns torch features with matching sample count."""
    Backend().set("cpu")
    features = np.random.rand(100, 10)

    td = TensorDataCreator.create(
        features,
        backend_name="cpu",
        data_type="time_series",
    )

    assert isinstance(td, TensorData)
    assert isinstance(td.features, torch.Tensor)
    assert td.features.shape[0] == features.shape[0]
    assert td.features.shape[1] == features.shape[1]


@pytest.mark.unit
def test_long_orientation():
    """Test long-orientation time-series reshaping.

    Checks that repeated term labels are pivoted into three logical series with
    three values each, producing a `(3, 3)` feature tensor."""
    X = pd.DataFrame({
        'terms': ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
        'vals': [1, 2, 3, 4, 5, 6, 7, 8, 9],
    })

    td = TensorDataCreator.create(
        X,
        backend_name="cpu",
        data_type="time_series",
        ts_orientation="long",
        ts_terms_idx="terms"
    )

    assert isinstance(td, TensorData)
    assert isinstance(td.features, torch.Tensor)
    assert td.features.shape[0] == 3
    assert td.features.shape[1] == 3


@pytest.mark.unit
def test_is_multichannel():
    """Test multichannel time-series TensorData creation.

    Checks that a 3D array keeps sample, timestep, and channel dimensions unchanged
    in the resulting feature tensor."""
    X = np.random.rand(100, 10, 3)

    td = TensorDataCreator.create(
        X,
        backend_name="cpu",
        data_type="time_series"
    )

    assert isinstance(td, TensorData)
    assert isinstance(td.features, torch.Tensor)
    assert td.features.shape[0] == X.shape[0]
    assert td.features.shape[1] == X.shape[1]
    assert td.features.shape[2] == X.shape[2]


@pytest.mark.integration
def test_update_idx_emb_enc():
    """Test index mapping when embedding and one-hot encoding are combined.

    Checks that numeric columns remain in expected positions and appended one-hot
    columns for `class`/`subclass` contain the expected indicator values after a text
    embedding step changes feature layout."""
    pytest.importorskip('sentence_transformers',
                        reason='optional transformer runtime is not installed')
    X = np.array([
        ["date wed NUMBER aug NUMBER NUMBER NUMBER NUMBER NUMBER from chris garrigues cwg",
            1, "A", "DOP", 0, 1],
        ["martin a posted tassos papadopoulos the greek sculptor behind",
            1, "A", "DROP", 0, 1],
        ["man threatens explosion in moscow thursday august NUMBER NUMBER NUMBER NUMBER pm",
            3, "B", "DOP", 1, 1],
    ], dtype=object)

    columns = ["text1", "number", "class", "subclass", "some", "target"]

    encoding_strategy = [{
        "method": EncodingMethodEnum.ohe,
        "features_idx": ["class", "subclass"]
    }]

    embedding_strategy = [{
        "method": EmbeddingMethodEnum.transformer,
        "model_name": "all-distilroberta-v1",
        "batch_size": 3,
        "device": torch.device("cpu"),
        "features_idx": ["text1"]
    }]

    td = TensorDataCreator.create(
        X,
        backend_name="cpu",
        features_names=columns,
        encoding_strategy=encoding_strategy,
        embedding_strategy=embedding_strategy
    )

    # unchanged features
    assert td.features[0, 0] == 1
    assert td.features[0, 1] == 0
    # ohe
    assert td.features[0, -4] == 1  # A
    assert td.features[0, -3] == 0  # A
    assert td.features[0, -2] == 1  # DOP
    assert td.features[0, -1] == 0  # DOP
    assert td.features[1, -4] == 1  # A
    assert td.features[1, -3] == 0  # A
    assert td.features[1, -2] == 0  # DROP
    assert td.features[1, -1] == 1


@pytest.mark.unit
def test_update_idx_enc():
    """Test index mapping with one-hot and label encoding strategies.

    Checks that named feature selectors are resolved correctly, one-hot output is
    appended in the expected order, and label-encoded values match reference rows."""
    X = np.array([
        [100, "A", "C", 10],
        [500, "B", "D", 20],
        [100, "A", "C", 30],
    ], dtype=object)

    features_names = ["A", "B", "C", "target"]

    encoding_strategy = [{
        "method": EncodingMethodEnum.ohe,
        "features_idx": ["B"]
    },
        {
        "method": EncodingMethodEnum.label,
        "features_idx": ["C"]
    }]

    td = TensorDataCreator.create(X, backend_name="cpu",
                                  features_names=features_names,
                                  encoding_strategy=encoding_strategy)
    assert isinstance(td, TensorData)
    assert td.features.shape[1] == 4
    assert td.features[0, 0] == 100
    assert td.features[0, 1] == 0
    assert td.features[0, 2] == 1
    assert td.features[0, 3] == 0

    assert td.features[1, 0] == 500
    assert td.features[1, 1] == 1
    assert td.features[1, 2] == 0
    assert td.features[1, 3] == 1


@pytest.mark.unit
def test_custom_encoders():
    """Test custom obligatory encoders with explicit implementations.

    Checks that custom handlers fill selected named columns with `1` and `-2`, and
    that resulting features match the reference numeric matrix."""
    X = np.array([
        [100, "A", "C", 10],
        [500, "B", "D", 20],
        [100, "A", "C", 30],
    ], dtype=object)

    features_names = ["A", "B", "C", "target"]

    class OnesFiller(AbstractPreprocessingHandler):
        def __init__(self):
            self.categorical_idx_ = None

        def fit(self, data: PreparedData, features_idx: Sequence[int]):
            self.categorical_idx_ = list(features_idx)
            return self

        def transform(self, data: PreparedData) -> PreparedData:
            xp = Backend().xp

            features = data.features

            n_rows = features.shape[0]
            n_cat = len(self.categorical_idx_)

            filled = xp.full((n_rows, n_cat), 1.0, dtype=float)

            features[:, self.categorical_idx_] = filled
            data.features = features

            return data

    class ConstantFiller(AbstractPreprocessingHandler):
        def __init__(self, constant=0.0):
            self.constant = constant

            self.categorical_idx_ = None

        def fit(self, data: PreparedData, features_idx: Sequence[int]):
            self.categorical_idx_ = list(features_idx)
            return self

        def transform(self, data: PreparedData) -> PreparedData:
            xp = Backend().xp

            features = data.features

            n_rows = features.shape[0]
            n_cat = len(self.categorical_idx_)

            filled = xp.full((n_rows, n_cat), self.constant, dtype=float)

            features[:, self.categorical_idx_] = filled
            data.features = features

            return data

    custom_strategy = [{
        "method": 'OneFiller',
        "features_idx": ["B"],
        "implementation": OnesFiller,
        "step_args": None,
    },
        {
        "method": 'ConstantFiller',
        "features_idx": ["C"],
        "implementation": ConstantFiller,
        "step_args": {"constant": -2.0},
    }]

    td = TensorDataCreator.create(X, backend_name="cpu",
                                  features_names=features_names,
                                  custom_strategy=custom_strategy)

    np_features = td.features.numpy()

    ref_X = np.array([
        [100, 1, -2],
        [500, 1, -2],
        [100, 1, -2],
    ], dtype=np.float32)

    assert isinstance(td, TensorData)
    assert np.allclose(np_features, ref_X, atol=1e-5)


@pytest.mark.unit
def test_custom_encoders_automatic_encoding():
    """Test custom encoder together with automatic categorical encoding.

    Checks that the custom handler fills column `B` with ones while remaining
    categorical column `C` is automatically label-encoded to the expected values."""
    X = np.array([
        [100, "A", "C", 10],
        [500, "B", "D", 20],
        [100, "A", "C", 30],
    ], dtype=object)

    features_names = ["A", "B", "C", "target"]

    class OnesFiller(AbstractPreprocessingHandler):
        def __init__(self):
            self.categorical_idx_ = None

        def fit(self, data: PreparedData, features_idx: Sequence[int]):
            self.categorical_idx_ = list(features_idx)
            return self

        def transform(self, data: PreparedData) -> PreparedData:
            xp = Backend().xp

            features = data.features

            n_rows = features.shape[0]
            n_cat = len(self.categorical_idx_)

            filled = xp.full((n_rows, n_cat), 1.0, dtype=float)

            features[:, self.categorical_idx_] = filled
            data.features = features

            return data

    custom_strategy = [{
        "method": 'OneFiller',
        "features_idx": ["B"],
        "implementation": OnesFiller,
        "step_args": None,
    }]

    td = TensorDataCreator.create(X, backend_name="cpu",
                                  features_names=features_names,
                                  custom_strategy=custom_strategy)

    np_features = td.features.numpy()

    # col "C" was encoded using label encoding
    ref_X = np.array([
        [100, 1, 0],
        [500, 1, 1],
        [100, 1, 0],
    ], dtype=np.float32)

    assert isinstance(td, TensorData)
    assert np.allclose(np_features, ref_X, atol=1e-5)


def _label_encoder_on_cpu():
    Backend().set('cpu')
    return LabelEncoder()


@pytest.mark.unit
def test_label_encoder_fit_transform_known_categories():
    """Known train categories are encoded to dense ids 0..n-1."""
    encoder = _label_encoder_on_cpu()
    train_features = np.array([["A"], ["B"], ["A"]], dtype=object)
    train_data = PreparedData(features=train_features.copy())

    encoder.fit(train_data, [0])
    encoded = encoder.transform(PreparedData(features=train_features.copy()))

    assert encoded.features[0, 0] == 0
    assert encoded.features[1, 0] == 1
    assert encoded.features[2, 0] == 0


@pytest.mark.unit
def test_label_encoder_transform_maps_unseen_categories_to_unknown_label():
    """Unseen non-missing test values are mapped to per-column unknown label."""
    encoder = _label_encoder_on_cpu()
    train_features = np.array([["A"], ["B"], ["A"]], dtype=object)
    encoder.fit(PreparedData(features=train_features), [0])

    test_features = np.array([["A"], ["C"], ["B"]], dtype=object)
    encoded = encoder.transform(PreparedData(features=test_features))

    assert encoded.features[0, 0] == 0
    assert encoded.features[1, 0] == 2
    assert encoded.features[2, 0] == 1


@pytest.mark.unit
def test_label_encoder_transform_preserves_nan():
    """Missing values stay NaN after label encoding."""
    encoder = _label_encoder_on_cpu()
    train_features = np.array([["A"], ["B"]], dtype=object)
    encoder.fit(PreparedData(features=train_features), [0])

    test_features = np.array([["A"], [np.nan]], dtype=object)
    encoded = encoder.transform(PreparedData(features=test_features))

    assert encoded.features[0, 0] == 0
    assert np.isnan(encoded.features[1, 0])


@pytest.mark.unit
def test_label_encoder_unknown_label_is_per_column():
    """Each encoded column uses its own unknown label equal to category count."""
    encoder = _label_encoder_on_cpu()
    train_features = np.array([
        ["A", "x"],
        ["B", "y"],
    ], dtype=object)
    encoder.fit(PreparedData(features=train_features), [0, 1])

    test_features = np.array([
        ["Z", "w"],
    ], dtype=object)
    encoded = encoder.transform(PreparedData(features=test_features))

    assert encoded.features[0, 0] == 2
    assert encoded.features[0, 1] == 2


@pytest.mark.unit
def test_create_predict_uses_train_obligatory_trace_without_target_split():
    train = np.array([
        [1.0, "A", 10.0, 0],
        [2.0, "B", 20.0, 1],
        [1.0, "A", 10.0, 0],
    ], dtype=object)
    test = np.array([
        [4.0, "B", 40.0],
        [5.0, "A", 50.0],
    ], dtype=object)
    encoding_strategy = [{
        "method": EncodingMethodEnum.ohe,
        "features_idx": [1],
    }]

    train_td = TensorDataCreator.create(
        train,
        backend_name="cpu",
        encoding_strategy=encoding_strategy,
    )
    test_td = TensorDataCreator.create(
        test,
        backend_name="cpu",
        state="predict",
        without_target=True,
        trace_uuid=train_td.trace_uuid,
    )

    expected = np.array([
        [4.0, 40.0, 0.0, 1.0],
        [5.0, 50.0, 1.0, 0.0],
    ], dtype=np.float32)

    assert test_td.trace_uuid == train_td.trace_uuid
    assert test_td.target is None
    assert test_td.features.shape == (2, 4)
    assert np.allclose(test_td.features.numpy(), expected, atol=1e-6)


@pytest.mark.unit
def test_create_predict_restores_custom_obligatory_model_from_trace():
    class LearnedMeanFiller(AbstractPreprocessingHandler):
        def __init__(self):
            self.features_idx = None
            self.mean_value = None

        def fit(self, data: PreparedData, features_idx: Sequence[int]):
            self.features_idx = list(features_idx)
            column = data.features[:, self.features_idx[0]].astype(float)
            self.mean_value = float(np.nanmean(column))
            return self

        def transform(self, data: PreparedData) -> PreparedData:
            data.features[:, self.features_idx] = self.mean_value
            return data

    train = np.array([
        [1.0, 2.0, 0],
        [3.0, 4.0, 1],
    ], dtype=object)
    test = np.array([
        [10.0, 100.0],
        [20.0, 200.0],
    ], dtype=object)
    custom_strategy = [{
        "method": "learned_mean",
        "features_idx": [1],
        "implementation": LearnedMeanFiller,
        "step_args": None,
    }]

    train_td = TensorDataCreator.create(
        train,
        backend_name="cpu",
        custom_strategy=custom_strategy,
    )
    test_td = TensorDataCreator.create(
        test,
        backend_name="cpu",
        state="predict",
        without_target=True,
        trace_uuid=train_td.trace_uuid,
    )

    assert test_td.trace_uuid == train_td.trace_uuid
    assert np.allclose(test_td.features[:, 1].numpy(
    ), np.array([3.0, 3.0], dtype=np.float32))


@pytest.mark.unit
def test_create_fit_predict_without_tensor_cache_keeps_trace_and_models(isolated_cache_dir):
    train = np.array([
        [1.0, "A", 0.0],
        [2.0, "B", 1.0],
        [1.0, "A", 0.0],
    ], dtype=object)
    test = np.array([
        [4.0, "B"],
        [5.0, "A"],
    ], dtype=object)
    encoding_strategy = [{
        "method": EncodingMethodEnum.label,
        "features_idx": [1],
    }]

    train_td = TensorDataCreator.create(
        train,
        backend_name="cpu",
        encoding_strategy=encoding_strategy,
        use_cache=False,
    )
    test_td = TensorDataCreator.create(
        test,
        backend_name="cpu",
        state="predict",
        without_target=True,
        trace_uuid=train_td.trace_uuid,
        use_cache=False,
    )

    with open(isolated_cache_dir / "traces" / f"{train_td.trace_uuid}.json", encoding="utf-8") as file:
        trace = json.load(file)

    obligatory_stage = trace["stages"][0]
    assert obligatory_stage["stage"] == "obligatory_preprocessing"
    assert obligatory_stage["tensor_data_path"] is None
    assert obligatory_stage["operation_path"].endswith(".pkl")
    assert obligatory_stage["models"][0]["model_path"].endswith(".pkl")
    assert test_td.trace_uuid == train_td.trace_uuid
    assert np.allclose(test_td.features.numpy(), np.array(
        [[4.0, 1.0], [5.0, 0.0]], dtype=np.float32))
