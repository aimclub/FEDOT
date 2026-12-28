Tabular data prediction
=======================

For classification and regression, split the rows before calling
``create_data()``. Here both CSV files have a column named ``target``.
You can also pass a pandas DataFrame, or a feature matrix and a target array.

.. code-block:: python

    from fedot import Fedot

    model = Fedot(problem='classification', metric='roc_auc', timeout=5)
    train = model.create_data('train.csv', target='target')
    pipeline = model.fit(train)
    pipeline.print_structure()

``fit()`` searches for a pipeline and fits the selected pipeline on the full
training set. To train a particular model instead, use
``model.fit(train, predefined_model='rf')``.

Use the training encodings for all subsequent data. Passing ``from_data=train``
also ensures that a categorical value has the same meaning in each split.

.. code-block:: python

    test = model.create_data('test.csv', target='target', from_data=train)
    labels = model.predict(test).predict
    probabilities = model.predict_proba(test, probs_for_all_classes=True)
    metrics = model.get_metrics(test)
    print(metrics)

``predict()`` returns a ``TensorData`` object. Its ``predict`` field contains a
Torch tensor. ``predict_proba()`` returns a tensor directly. To predict from
a table without the target column, use ``model.predict(new_features).predict``.
For regression, initialize ``Fedot(problem='regression', metric='rmse')``
and skip the call to ``predict_proba()``.

Examples
~~~~~~~~

* :doc:`Classification from training to inference </examples/classification_example>`
* :doc:`Running on GPU </advanced/gpu_evaluation>`
* :doc:`Saving and loading models </basics/pipeline_save_load>`
* `Classification example <https://github.com/aimclub/FEDOT/blob/master/examples/simple/classification/api_classification.py>`_
* `Regression example <https://github.com/aimclub/FEDOT/blob/master/examples/simple/regression/api_regression.py>`_
