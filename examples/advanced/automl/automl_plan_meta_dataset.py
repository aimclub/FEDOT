"""Collect meta-dataset records: the same data fitted with several run plans.

Each record holds the data profile, the applied plan, the test metric and the fit time, so a learned
planner can be trained to choose the plan from the profile.
"""
import json
import time
from pathlib import Path

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from fedot import Fedot
from fedot.api.api_utils.automl_plan_rules import profile_data, suggest_plan
from fedot.api.automl_plan import AutoMLPlan, SamplingPlan, SearchPlan

PLANS = {
    'default': AutoMLPlan(),
    'rules': suggest_plan,
    'subset_then_refit': AutoMLPlan(sampling=SamplingPlan(rows=2000, final_rows=8000), source='subset_then_refit'),
    'single_models': AutoMLPlan(search=SearchPlan(initial_operations=('logit', 'lgbm'), always_compose=True),
                                source='single_models'),
}


def run(output: Path, timeout: float = 1.):
    features, target = make_classification(n_samples=12000, n_features=20, n_informative=8, n_classes=3,
                                           random_state=0)
    x_train, x_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=0)
    with output.open('a') as records:
        for name, plan in PLANS.items():
            model = Fedot(problem='classification', timeout=timeout, seed=0, with_tuning=False, automl_plan=plan)
            train = model.create_data(features=x_train, target=y_train)
            started = time.perf_counter()
            model.fit(train)
            seconds = time.perf_counter() - started
            metrics = model.get_metrics(model.create_data(features=x_test, target=y_test, from_data=train))
            profile = model.data_profile or profile_data(train, model.params.task.task_type)
            records.write(json.dumps({'dataset': 'synthetic_3_classes', 'plan_name': name,
                                      'profile': profile.to_dict(), 'plan': model.applied_plan.to_dict(),
                                      'metrics': metrics, 'seconds': seconds}) + '\n')


if __name__ == '__main__':
    run(Path('automl_plan_meta_dataset.jsonl'))
