import pandas as pd
from sklearn.model_selection import train_test_split

from fedot import Fedot
from fedot.core.utils import fedot_project_root


def get_kc2_data():
    rows = pd.read_csv(f'{fedot_project_root()}/examples/real_cases/data/kc2/kc2.csv')
    rows['problems'] = (rows['problems'] == 'yes').astype(int)
    train, test = train_test_split(rows, test_size=0.2, random_state=42, stratify=rows['problems'])
    model = Fedot(problem='classification')
    train_data = model.create_data(train, target='problems')
    return train_data, model.create_data(test, target='problems', from_data=train_data)


def run_classification(train_data, test_data,
                       timeout: float = 5, visualize=False):
    auto_model = Fedot(problem='classification',
                       timeout=timeout, n_jobs=8,
                       early_stopping_iterations=None, )
    auto_model.fit(train_data)
    prediction = auto_model.predict(test_data).predict
    metrics = auto_model.get_metrics(test_data)
    print(metrics)
    if visualize:
        auto_model.current_pipeline.show()
        auto_model.plot_prediction()
    return prediction


def run_classification_baseline(train_data, test_data, timeout: float = 5):
    baseline_model = Fedot(problem='classification', timeout=timeout)
    baseline_model.fit(train_data, predefined_model='rf')
    metrics = baseline_model.get_metrics(test_data)
    print(metrics)


if __name__ == '__main__':
    train_data, test_data = get_kc2_data()
    run_classification_baseline(train_data, test_data)
    run_classification(train_data, test_data,
                       timeout=5.0, visualize=True)
