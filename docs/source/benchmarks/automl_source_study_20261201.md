# Further source-derived improvements while H43 is prepared/running

No H43 outer labels/scores are used to choose ideas. Current candidate and queue
will remain frozen; these prototypes are separate from its runtime.

## Dependency-aware inference admission

AutoGluon commit64bd5b4b6631da65cadd77860a5b0dbee899f7f3,
tabular/src/autogluon/tabular/trainer/abstract_trainer.py:735-855,
SHA6833859bfc299008e68a92394b78a90cabf0d5544fba79600cbb76a9e7bac75f.
_filter_base_models_via_infer_limit uses measured prediction time including
ancestors, an explicit inference allowance and optional headroom, then removes
lower-validation-score candidates until the dependency set fits. This is a
greedy heuristic, not an optimal knapsack solver or future-time guarantee.

Transfer implemented as dependency_latency.py: cost of the union of ancestors,
counting a shared predecessor once; reject absent/nonfinite timing and cycles;
accept an explicit ranking and budget. Five synthetic unit cases passed.04s.
Example: two2s heads share a4s predecessor: total8s, not12s. No models/datasets
were fitted, no historical ensemble/temperature screen was rerun, and no new
OOF blend or real-data admission is claimed. Next actual use would require
batch-matched TRAIN-only prediction timings and a separate frozen protocol.

## LightAutoML regularization path: useful, not yet admitted

LightAutoML commit2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a,
lightautoml/ml_algo/torch_based/linear_model.py,
SHA5acb36c05e44620002e6069d31ad02db60ec82bf3d8de8670fc97cf7f3c69d51.
LinearLBFGS carries its model through a fixed regularization path, stores the
best validation checkpoint, and stops after successive nonimprovements. That
explains why more optimizer iterations alone need not improve predictive loss.
It is a different mechanism from repeated warm-start fits at one C in H40.

Do not transplant its long C list into the campaign: this would add paid
validation selection, require fresh TRAIN-only confirmation and risk reopening
closed hyperparameter screens. It is retained as a source-backed design option,
not another unbounded parameter sweep or an explanation proven by H42.

Duplicate/constant/importance pruning and naive ensembles were checked against
the existing H4/H36-H39 reports and not repeated. The scoped quantile integration
also leaves H42's transform-only optimization separate: no unmeasured extra
change is bundled into the full comparison.
