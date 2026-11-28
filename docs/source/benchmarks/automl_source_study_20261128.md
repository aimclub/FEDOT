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

### 2. Preserve selected training duration when refitting — second transfer

AutoGluon LGBModel records
[best_iteration/current_iteration in params_trained](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/models/lgb/lgb_model.py#L456).
CatBoostModel similarly records
[tree_count_](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/models/catboost/catboost_model.py#L337).
[AbstractModel.convert_to_refit_full_template](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/core/src/autogluon/core/models/abstract/abstract_model.py#L2725)
merges learned training parameters into the refit template. For a bagged model,
[_get_compressed_params](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/core/src/autogluon/core/models/ensemble/bagged_ensemble_model.py#L1741)
uses `round(mean(values))` for integer child parameters.

This separates selection with a validation set from full-row fitting with a
selected finite horizon. It differs from merely reserving more refit time (H5)
or disabling eval while retaining a fixed ceiling (H14/H19). After H34 passed its
audited gate, H35 separately implements the integer-mean rule and full-row refit.
H34 retained tree counts, not `best_iteration_` itself: for this three-class GBDT,
147/102/150 trees correspond to 49/34/50 retained rounds. Do not mislabel these as
directly observed `best_iteration_`. Rounded mean gives 44, below the old ceiling100.
H35 binds these counts to the selected graph's confirmation models, rejects partial
or incompatible records, and fits once with `n_estimators=44,use_eval_set=False`.
All other selected graph parameters remain unchanged; the existing no-eval wrapper
normalizes early stopping to None. This is a correctness/resource contract, not a
new validation-quality comparison. There is no evidence yet that it helps fabert.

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

## H34 audited result

COMPLETE 2026-11-28T19:28:35Z, all1590hashes verified before separate read-only audit;
JSON exact, processes absent. Audit e882f6b2a60fbbd6de51a548f8e2fb055b29b5235e02e3512a796153341f5ece.
Initial .4786680228945414 reproduces H29 native exactly; selected and confirmed
.4709436642332247 (about1.61% reduction). All three fold guardrails pass. Four
valid proposals, 19 real pipeline/model fits, API5.416988s/process26.719563s;
stage40.654883s. Existing final-selection logic returns the tuned graph.
Selected colsample_bytree .7774056314321561, num_leaves94; all other settings unchanged.
This positive TRAIN result justifies retaining the experimental implementation,
not default admission or independent generalization. H29 historical broad search
is context only: different spaces consume the seeded stream differently.

## H35 prospective learned-round refit contract

One actual Pipeline.fit on all90 retained syntheticTRAIN rows, with captured
adapter/API data preparation and H34's selected graph. No new tuning/CV/composition
or full Fedot.fit lifecycle claim. Learned horizon44 derived above; no horizon list
or ceiling increase. Verify actual LGBM fit consumes90rows, evalsetabsent, only time
callback, exactly44iterations/132trees, original selected parameters, finite90x3
TRAIN predictions and saved Booster round-trip metadata. Predictions are diagnostic
only; do not compare self-loss with CV or claim out-of-sample quality.
One8threadworker, perfit21.6s/worker60+5/stage90/external120+5, no retries.
Independent read-only audit reloads the Booster without refitting/predicting it.

## H35 audited result and scope of the transfer

COMPLETE2026-11-28T19:34:27Z. All1526manifest hashes verified before a separate
framework read-only audit; exact saved JSON and process absence confirmed.
Audit c7a0d2761ab7581ddd4863aef7a7822762f25e27e56c15c8929847d29be6c7c3.
One model fit consumed all90rows with44rounds/132trees and only the time-limit
callback. Fit .172997s/process15.444214s/stage20.429564s, all within limits.
Serialized Booster counts and finite TRAIN probability arrays validated.
Correctness/resource contract PASS; predictive quality was deliberately not tested.

Both borrowed mechanisms now have experimental implementations and audited checks.
H34 supplies a small positive explored-TRAIN signal; H35 supplies refit correctness.
Neither is enabled in general FEDOT defaults, and their combination has not been
validated on independent data or a full AMLB run. Further confirmation requires a
separate prospective protocol; this source study does not authorize repeating closed
screens, another fabert outer fold, or promoting the experimental policy.
