Automated pipeline creation
---------------------------

Use the same files as in :doc:`manual_creation`. Omitting ``predefined_model``
starts a pipeline search. This example uses the fast training preset and
a three-minute budget with hyperparameter tuning disabled.

.. code:: python

   from fedot import Fedot

   model = Fedot(problem='classification', timeout=3, preset='fast_train',
                 with_tuning=False, seed=42)
   train = model.create_data('train.csv', target='target')
   pipeline = model.fit(train)
   pipeline.print_structure()

Use the held-out rows to compare this pipeline with the manual one.

.. code:: python

   validation = model.create_data('validation.csv', target='target', from_data=train)
   labels = model.predict(validation).predict
   print(model.get_metrics(validation))

See :doc:`/basics/tabular_data` for more input formats and :doc:`/api/api`
for the available search parameters.
