Classification example
======================

This example uses a binary classification dataset included with scikit-learn.
Hold out a test set before preparing the training data.

.. code-block:: python

    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    from fedot import Fedot

    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

Choose a five-minute search budget and ROC AUC as the metric.

.. code-block:: python

    model = Fedot(problem='classification', metric='roc_auc', timeout=5)
    train = model.create_data(X_train, target=y_train)
    pipeline = model.fit(train)
    pipeline.print_structure()

Prepare test data with the training encodings and evaluate the fitted pipeline.

.. code-block:: python

    test = model.create_data(X_test, target=y_test, from_data=train)
    labels = model.predict(test).predict
    probabilities = model.predict_proba(test, probs_for_all_classes=True)
    print(model.get_metrics(test, metric_names=['roc_auc', 'f1'], rounding_order=4))

``Fedot.save()`` saves both the fitted pipeline and the information needed
to prepare new features. You can then predict directly on raw features.

.. code-block:: python

    model.save('classifier')
    restored = Fedot(problem='classification')
    restored.load('classifier')
    new_labels = restored.predict(X_test).predict

See :doc:`/basics/pipeline_save_load` for standalone pipeline serialization.
