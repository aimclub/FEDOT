import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from fedot import Fedot
from fedot.core.utils import fedot_project_root


def run_regression_example(visualise: bool = False, with_tuning: bool = True,
                           timeout: float = 2., preset: str = 'auto', use_stats: bool = False):
    data_path = f'{fedot_project_root()}/examples/real_cases/data/cholesterol/cholesterol.csv'

    train_rows, test_rows = train_test_split(pd.read_csv(data_path), test_size=0.2, shuffle=False)
    problem = 'regression'

    composer_params = {'history_dir': 'custom_history_dir',
                       'preset': preset, 'use_stats': use_stats}
    auto_model = Fedot(problem=problem, seed=42, timeout=timeout, logging_level=logging.FATAL,
                       with_tuning=with_tuning, **composer_params)

    train = auto_model.create_data(train_rows, target='target')
    auto_model.fit(train)
    test = auto_model.create_data(test_rows, target='target', from_data=train)
    prediction = auto_model.predict(test).predict
    if visualise:
        auto_model.history.save('saved_regression_history.json')
        auto_model.plot_prediction()
    print(auto_model.get_metrics(test))
    return prediction


if __name__ == '__main__':
    run_regression_example(visualise=True)
