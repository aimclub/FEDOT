Example of project import and export
====================================

When you are working with the FEDOT framework, it becomes necessary to reproduce the created pipeline on another
computer with the available data. To do this, there are simple functions for exporting and importing **`project`**
. **'Project'** in this context means: pipeline, data, and logs.

Exporting a project
-------------------
Creating a pipeline using the composer. We set parameters for the composer and after the evolutionary algorithm works,
the composer returns the best generated pipeline.

To share a project or continue working with this thread on another computer, you can
use the function: **'export_project_to_zip'**:

.. code-block:: python

    from fedot.utilities.project_import_export import export_project_to_zip

    export_project_to_zip('project_name.zip', pipeline, train_data, test_data, log_file_name='project_name_log.log')

pipeline will be converted to JSON format, TensorData objects (built by ``create_data``, the test data with
``from_data=train_data``) to torch files. The whole folder
will be compressed to zipfile: ``~/Fedot/projects/project_name.zip``.

Import project
--------------
To convert *FEDOT pipeline* back into *Python Object* and the data files into *TensorData Objects*
that the framework is ready to work with, you need to call the function **'import_project_from_zip'**:

.. code-block:: python

    from sklearn.metrics import roc_auc_score as roc_auc
    from fedot.core.backend.array_conversions import as_numpy
    from fedot.utilities.project_import_export import import_project_from_zip

    pipeline, train_data, test_data, opt_history = import_project_from_zip('~/project_name.zip')

    pipeline.fit(train_data)
    prediction = pipeline.predict(test_data, output_mode='probs')

    print(roc_auc(as_numpy(test_data.target), as_numpy(prediction.predict)))



The function returns a ready-made *Python Object pipeline*, *TensorData* objects and optimisation history (if exported).

With the API, ``Fedot.export_as_project('project_name.zip')`` exports the fitted model with its train and test data,
and ``Fedot().import_as_project('project_name.zip')`` restores a model that predicts like the exported one.

Now you can upload, export, and share your project in ZIP format.
