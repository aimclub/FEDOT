# TensorData and tabular neural models

Updated: 2026-09-26, after the TensorData contract hardening in `d1875e7a`.

## Runtime contract

`TensorData` is now the native pipeline container. It owns prepared Torch
tensors, row labels, feature metadata, task/type information and an optional
`PreparationState`. Creation validates row alignment immediately and keeps
`features`, `target`, `predict` and tensor `idx` on one device.

Use the public creation boundary so prediction reuses fitted preprocessing:

```python
from fedot import Fedot, create_data

train = create_data(X_train, target=y_train, backend='cpu')
test = create_data(X_test, from_data=train, backend='cpu')

model = Fedot(problem='classification')
model.fit(train, predefined_model='torch_mlp')
prediction = model.predict(test)
```

`TensorDataCreator` remains the implementation shell, but new application and
benchmark code should prefer `create_data(..., from_data=train)`. Recreating
test data independently can fit a second preprocessing state and invalidate a
quality comparison.

The `InputData` bridges are compatibility boundaries for legacy execution such
as the recursive OOF evaluator. They are not the main storage path and a bridge
must reject an invalid row index instead of generating a replacement.

## Native Torch models

The native pool contains:

- `torch_linear` and `torch_mlp` for classification;
- `torch_linear_reg` and `torch_mlp_reg` for regression;
- the experimental `tabm`, `ft_transformer`, `tab_resnet` and `realmlp`
  classification/regression variants.

These models and the `hist_gb`, `ebm` and `extra_trees` families belong to the
default composer pool (`best_quality`, `auto`), except `ft_transformer`, `tabm`,
`realmlp` and `ebm`: one fit takes tens of seconds and stalls a whole generation,
so without a dataset-size based selection they are tagged `non-default` (used only
via `predefined_model` or `available_operations`).
`fast_train` adds only the fast ones (`torch_mlp*`, `torch_linear*`, `hist_gb*`,
`extra_trees`); `stable` leaves out `tab_resnet`.
`tabm`, `rtdl-revisiting-models`, `pytabkit` and `interpret-core` (for `ebm`)
are `extra` dependencies: operations whose declared `requires` cannot be
imported are removed from the search pool before composing.

- The lightweight Torch models consume the prepared `TensorData` tensors
  directly. `fit` reads batching, hidden sizes, validation split, early stopping
  and random state from the operation parameters and keeps the fitted scaling
  statistics. `torch_linear_reg` is solved in closed form (minimum-norm least
  squares) and ignores the iterative-training parameters.
- TabM, FT-Transformer and ResNet share one fit/predict lifecycle
  (`NeuralTabularModelImplementation`). The internal validation split is the
  shared Torch splitter with `row_origin_idx` groups; when no validation is
  possible, all rows are used for training without early stopping. Feature
  preprocessing runs on CPU with sklearn; targets, softmax, TabM member
  averaging and inverse target scaling stay in Torch on the model device.
  RealMLP is trained by `pytabkit`.
- TabM and the RTDL networks receive the numerical block and the original
  categories (`TensorData.get_not_encoded_data()`), so each source category is
  one embedded column rather than its one-hot expansion. RealMLP receives the
  same blocks as a pandas frame with `category` columns, or the encoded
  features with `enable_categorical=False` (a tuned parameter).
- `device='auto'` follows the actual input tensor device for every family,
  including a CUDA ordinal such as `cuda:1`; inside a pipeline the execution
  device is set explicitly. `n_jobs` limits Torch threads only during the
  model's own fit/predict.
Predictions are returned on the input device and attached by creating a new
`TensorData`; model strategies do not mutate the caller's container.

For a secondary pipeline node, parent output selection is semantic:

- a model parent contributes `predict`;
- a data-operation parent contributes transformed `features`;
- merged values become the child node's `features`, and `predict` is cleared.

The selection is planned from the parent operation role, not inferred only from
whether a value happens to be present in `predict`.

## Legacy sklearn models

Classic sklearn implementations still require host-compatible arrays and do
not become GPU models merely because their input originated as TensorData.
`MLPRegressor`, tree ensembles and similar operations therefore remain useful
compatibility baselines. Native Torch or cuML implementations should be chosen
when device-resident training is the objective.

## Remaining limitations

- Some legacy operations still convert tensors to NumPy internally.
- The recursive OOF executor deliberately uses an isolated InputData execution
  path until every pipeline operation is TensorData-native.
- GPU acceleration is workload-dependent: small linear models can be slower on
  GPU because transfer and kernel-launch overhead dominate.
- External tabular neural packages may perform their own CPU preprocessing even
  when their training module uses Torch.

The next migration steps are to keep expanding the native model/operation pool,
remove compatibility bridges only after their callers are gone, and evaluate
quality and end-to-end speed on datasets appropriate for each model class.
