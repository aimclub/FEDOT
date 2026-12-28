from fedot.preprocessing.planner.auto_create_step import MAX_OHE_BYTES, OHE_VALUE_BYTES, choose_label_ohe_plan
from fedot.preprocessing.tools.preprocessor_types import EncodingMethodEnum

STATS = [{'column': 0, 'n_unique': 3}, {'column': 1, 'n_unique': 40}]


def test_small_categorical_columns_are_one_hot_encoded():
    plan = choose_label_ohe_plan(STATS, n_rows=1000)

    assert plan == {0: EncodingMethodEnum.ohe, 1: EncodingMethodEnum.ohe}


def test_one_hot_columns_that_exceed_the_memory_budget_are_label_encoded():
    rows = MAX_OHE_BYTES // (OHE_VALUE_BYTES * 10)  # ten one-hot columns fit the budget

    plan = choose_label_ohe_plan(STATS, n_rows=rows)

    assert plan == {0: EncodingMethodEnum.ohe, 1: EncodingMethodEnum.label}
