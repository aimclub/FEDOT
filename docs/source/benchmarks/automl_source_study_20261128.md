# AutoGluon / LightAutoML: source study and first FEDOT transfer

Read-only upstream checkouts on 2026-11-28 (no dependencies installed):

- AutoGluon `64bd5b4b6631da65cadd77860a5b0dbee899f7f3`.
- LightAutoML `2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a`.

Both repositories carry Apache-2.0 licenses. The new diagnostic is an independent
implementation of a policy idea, not copied upstream code. These are source
snapshots, not a claim about the versions installed in previous benchmarks.

## Ideas grounded in code

### 1. Spend a small tuning budget on fewer dimensions — first transfer

LightAutoML's [BoostLGBM._get_default_search_spaces](https://github.com/sb-ai-lab/LightAutoML/blob/2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a/lightautoml/ml_algo/boost_lgbm.py#L183)
always exposes `feature_fraction` and `num_leaves`; it adds bagging and leaf
Hessian only above 30 estimated trials, regularization above 100. Its tuner
[passes an estimated trial count to the objective](https://github.com/sb-ai-lab/LightAutoML/blob/2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a/lightautoml/ml_algo/tuning/optuna.py#L198).
Although timing callbacks update the tuner's estimate, this source passes a
value into the objective closure; do not describe it as proven per-trial
dynamic resizing of the search space.

FEDOT's current LGBM space samples 12 parameters; the H29 four-proposal search
sampled additional values absent from the explicit incumbent graph. That
behavior is valid, but H30–H32 showed that one sampled leaf-size setting can
produce a valid yet useless constant model on this small TRAIN partition.

H34 borrows the *dimensionality rule*, not LightAutoML's numerical defaults:
only `colsample_bytree` (LightGBM alias of `feature_fraction`) and `num_leaves`
vary when the explicit trial estimate is at most 30. Domains remain FEDOT's
`.4..1` and integer `2..256`; all explicit incumbent parameters are preserved
through singleton spaces. Missing model parameters keep the existing wrapper's
defaults. Above 30 trials the experimental helper declines to override search.
No global PipelineSearchSpace or model patch. No leaf-size list or tree increase.

### 2. Preserve selected training duration when refitting — useful next candidate

AutoGluon LGBModel records
[best_iteration/current_iteration in params_trained](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/models/lgb/lgb_model.py#L456).
CatBoostModel similarly records
[tree_count_](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/models/catboost/catboost_model.py#L337).
[AbstractModel.convert_to_refit_full_template](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/core/src/autogluon/core/models/abstract/abstract_model.py#L2725)
merges learned training parameters into the refit template.

This separates selection with a validation set from full-row fitting with a
selected finite horizon. It differs from merely reserving more refit time (H5)
or disabling eval while retaining a fixed ceiling (H14/H19). Before any FEDOT
transfer, define how several CV best-iteration values become a single horizon,
charge the full refit, and test failure/partial-fold behavior. Not implemented
or admitted by the H34 protocol; there is no evidence yet that it helps fabert.

### 3. Make initial values explicit; do not confuse a random trial with native

AutoGluon's [LGBM search-space objects](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/models/lgb/hyperparameters/searchspaces.py#L18)
carry explicit defaults, including leaf size 20 and 31 leaves. This is a useful
API distinction between an initial model and a search distribution, not proof
that every HPO scheduler evaluates defaults first. FEDOT already evaluates and
protects its native initial model; H34 preserves that behavior and independently
checks returned history/fitness. No duplicate default evaluation is added.

### 4. Blend validation/OOF probabilities; prune unnecessary members

AutoGluon's [EnsembleSelection](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/core/src/autogluon/core/models/greedy_ensemble/ensemble_selection.py#L48)
greedily adds predictions, keeps the best prefix, handles finite-score failures,
and prefers already used members in ties. Its weighted ensemble then prunes
unused base models. LightAutoML's
[WeightedBlender](https://github.com/sb-ai-lab/LightAutoML/blob/2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a/lightautoml/automl/blend.py#L283)
uses bounded coordinate optimization, a simplex weight constraint and member
pruning; it also renormalizes contributions on rows with missing predictions.

These are more specific than equal-weight averaging. However H4 already closed
OOF/equal-blend/temperature screens. This review does not reopen H4 or claim
missing-fold renormalization produces a valid full CV estimate. A new ensemble
experiment would need distinct prospective evidence, matching OOF rows and a
separate confirmation set; none is launched here.

### 5. Resource estimates are inputs to policy, not guarantees

LightAutoML [PipelineTimer/TaskTimer](https://github.com/sb-ai-lab/LightAutoML/blob/2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a/lightautoml/utils/timer.py#L73)
allocates remaining time by task weights and reserves overhead. AutoGluon's
boosting wrappers pass remaining wall time to callbacks and record trained
iterations. FEDOT H8/H18 already cover paid timing and headroom; copying another
timer would repeat that mechanism. Keep hard process limits and charge imports,
serialization and cleanup independently of model-level time estimates.

## H34 prospective experiment

Exactly one invocation of the actual isolated FEDOT adapter factory, Fedot.fit,
ApiComposer original fallback, TunerBuilder and seeded SimultaneousTuner. Supplied
H29 native LGBM<-scaling graph; no live composition/parent transport claim.
Four proposals, three-fold CV seed42, tuner104760/model104735, 8 threads.
Only the per-builder two-dimensional space changes. All inherited runtime/vendor/
adapter/H13 model files remain unchanged. Paid flag remains ineligible/original.

Use retained H29 90x6 synthetic TRAIN only. Initial CV must reproduce all three
retained native probability arrays exactly. No old complete job/control search
is rerun; the mandatory initial check belongs to the new tuning invocation.
Inspect six valid CV evaluations (initial, four proposals, confirmation), history
lineage and ORIGINAL .05% return threshold, final TRAIN refit and constructors.
The model-quality screen separately requires >=1% mean CV loss reduction versus
native, with every confirmation fold <=1.02 native. Those are explored selection
rows, not independent confirmation/generalization. No outer labels are accessed.

Original API216/perfit21.6; strict wholeworker90s+5killgrace, stage120/external150+5.
At least19 actual pipeline fits are expected, not zero fits. No retry, widening,
new ceiling or default/fullpair admission after a negative gate. Contracts on a
different30row/8tree fixture precede prospective commit/push and immutable launch.
After completion verify manifest first, independently audit probabilities/history/
selection/budgets and process absence. Report contract and quality gates separately.
