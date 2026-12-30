Run Plan and Meta-Learning (experimental)
=========================================

FEDOT makes many run-level decisions besides the pipeline search itself: which pipelines start the
search, which models are in the pool, whether the evolution runs at all, how many folds and individuals
are used, and on which rows the search and the final fit run. By default these decisions come from
built-in rules. ``AutoMLPlan`` collects them in one immutable object, so that a meta-learner, an experiment
or a user can choose them per dataset.

The default plan reproduces the built-in rules, so FEDOT behaves as before unless a plan is given.

Fixed plan
----------

.. code-block:: python

    from fedot import Fedot
    from fedot.api.automl_plan import AutoMLPlan, SamplingPlan, SearchPlan

    plan = AutoMLPlan(
        search=SearchPlan(initial_operations=('lgbm', 'catboost'), extra_operations=('tabm',),
                          always_compose=True, cv_folds=3),
        # search on 20k random rows, fit the final pipeline on 80k rows
        sampling=SamplingPlan(strategy='random', rows=20_000, final_rows=80_000),
    )
    model = Fedot(problem='classification', timeout=10, automl_plan=plan)

Explicit ``Fedot`` parameters take precedence over the parameters of the plan.

.. list-table:: Plan fields
   :header-rows: 1

   * - Field
     - Decision
   * - ``search.initial_operations``
     - single-model pipelines that start the search instead of the default initial assumptions
   * - ``search.extra_operations``
     - models added to the preset pool, e.g. networks that are not in the default pool
   * - ``search.always_compose``
     - run the evolution even when the fit time of the initial assumption suggests skipping it
   * - ``search.fixed_budget``
     - keep the requested population and folds instead of reducing them for expensive data
   * - ``search.cv_folds``, ``pop_size``, ``with_tuning``, ``max_pipeline_fit_time``
     - regular Fedot parameters chosen per dataset
   * - ``sampling.strategy``, ``rows``
     - rows for the search: ``random`` (classes with few rows are kept whole) or a Sampling-Zoo subset strategy
   * - ``sampling.final_rows``
     - rows for the final fit, drawn the same way; ``None`` reuses the search rows

Planner
-------

A planner is a callable that receives the ``DataProfile`` of the training data (rows, features, classes and
minority share, shape of the regression target) and returns a plan. ``Fedot`` calls it when ``fit`` starts:

.. code-block:: python

    from fedot.api.api_utils.automl_plan_rules import suggest_plan

    model = Fedot(problem='regression', timeout=10, automl_plan=suggest_plan)
    model.fit(train)
    print(model.data_profile, model.applied_plan)

``suggest_plan`` is a rule-based baseline for a learned meta-learner. Its rules restate one study: 12
AutoML Benchmark datasets with 80k--880k rows, a 12-minute search and one seed. The table shows the test
metric relative to the search on all rows, in %; positive is better.

.. list-table:: Sampling study (one seed)
   :header-rows: 1

   * - Variant
     - Median
     - Better than all rows
   * - search on 20k random rows
     - -2.8
     - 1/12
   * - search on 20k rows, final fit on 80k rows
     - -0.3
     - 6/12
   * - 4 chunks of 20k rows, local experts
     - -0.9
     - 4/12

* All rows stay best for balanced or imbalanced binary classification (Higgs, airlines, albert,
  porto-seguro) and below about 250k rows.
* Elsewhere the search on all rows completes only 3--4 generations. Searching on 20k rows and fitting the
  final pipeline on 80k rows wins on covertype (+25%), Yolanda and nyc-taxi.
* A heavy regression tail with rare repeated target values is signal: leverage sampling keeps it (Buzz,
  +24% over random rows). With a frequent modal target value the tail behaved as noise (nyc-taxi), and
  random rows were better.

The rules are fitted to these datasets; they are a transparent starting point, not tuned defaults.
Strategies other than ``random`` need Sampling-Zoo with its subset strategies (``leverage_subset``,
``difficulty_subset``).

Collecting a meta-dataset
-------------------------

After ``fit``, ``data_profile`` and ``applied_plan`` describe the run, and ``AutoMLPlan.to_dict()`` /
``from_dict()`` serialize the plan. One record per run (profile, plan, metric, time) is a row of the
meta-dataset for a learned planner; see ``examples/advanced/automl/automl_plan_meta_dataset.py``.

Next steps
----------

* A learned planner over a small set of candidate plans, trained to beat the default plan with a
  conservative fallback, and an optional second planning point after the initial assumptions are fitted.
* Plan fields for data with a special structure, where row selection or preparation for a sample
  measurably helps: statistics of high-cardinality categories computed on all rows, a per-class
  label-noise filter for small samples, aggregation of duplicate rows with conflicting labels, and
  tail enrichment or inverse-density sampling for regression with a predictable heavy tail.
* Final-stage decisions: refit vs. averaged fold models, and an ensemble of the final population on
  out-of-fold predictions.
