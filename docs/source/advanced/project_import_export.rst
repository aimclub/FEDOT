Sharing a project
=================

Project archives contain the pipeline, training and test rows, and optionally the
optimization history and logs. To save only the fitted model and training
encodings, see :doc:`/basics/pipeline_save_load`.

.. code-block:: python

    from fedot import Fedot

    model = Fedot(problem='classification')
    train = model.create_data('train.csv', target='target')
    model.fit(train, predefined_model='rf')
    test = model.create_data('test.csv', target='target', from_data=train)
    model.predict(test)
    model.export_as_project('project.zip')

    restored = Fedot(problem='classification')
    restored.import_as_project('project.zip')
    labels = restored.predict(restored.test_data).predict

The archive stores ``TensorData`` in ``train_data.pt`` and ``test_data.pt``.
For older projects with CSV data files, use FEDOT 0.7.5. Import projects
only from trusted sources. See ``examples/project_import_export.py`` for the
lower-level functions that export a pipeline and its data directly.
