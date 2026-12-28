Manual pipeline creation
------------------------

To choose the pipeline structure yourself, pass a pipeline to
``Fedot.fit()`` as ``predefined_model``. In this example, both CSV files have
a target column named ``target``.

.. code:: python

   from fedot import Fedot
   from fedot.core.pipelines.node import PipelineNode
   from fedot.core.pipelines.pipeline import Pipeline

   model = Fedot(problem='classification', seed=42)
   train = model.create_data('train.csv', target='target')
   validation = model.create_data('validation.csv', target='target', from_data=train)

The final nearest-neighbour classifier receives predictions from logistic
regression and XGBoost as input features.

.. code:: python

   parents = [PipelineNode('logit'), PipelineNode('xgboost')]
   pipeline = Pipeline(PipelineNode('knn', nodes_from=parents))
   model.fit(train, predefined_model=pipeline)
   labels = model.predict(validation).predict
   print(model.get_metrics(validation))

You can also pass a single model name such as ``'rf'``, or use
``predefined_model='auto'`` to fit the initial pipeline for this task.
To search for alternative structures, see :doc:`automated_creation`.
