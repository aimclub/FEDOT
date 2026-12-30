# Tabular neural models

Prepare training rows once. Passing `from_data=train` reuses their category and
target encodings. For prediction without metrics, `model.predict(X_test)` also
accepts raw features and applies the saved training preparation.

```python
from fedot import Fedot

model = Fedot(problem='classification')
train = model.create_data(X_train, target=y_train, backend='cpu')
model.fit(train, predefined_model='torch_mlp')
test = model.create_data(X_test, target=y_test, from_data=train)
labels = model.predict(test).predict
probabilities = model.predict_proba(test, probs_for_all_classes=True)
metrics = model.get_metrics(test)
```

## Model selection

| Classifier | Regressor | Implementation |
| --- | --- | --- |
| `torch_linear` | `torch_linear_reg` | Torch, with a least-squares solve for regression |
| `torch_mlp` | `torch_mlp_reg` | Torch |
| `tab_resnet` | `tab_resnetreg` | rtdl-revisiting-models |
| `ft_transformer` | `ft_transformerreg` | rtdl-revisiting-models |
| `tabm` | `tabmreg` | tabm |
| `realmlp` | `realmlpreg` | pytabkit |

TabM, FT-Transformer and RealMLP require explicit selection through
`predefined_model` or `available_operations`. Install the corresponding optional
dependencies before selecting them. The pipeline uses the input device for
these networks. Use `backend='cuda:0'` with a supported CUDA environment.

TabM, FT-Transformer and ResNet share training and prediction code. They use
the original categorical columns and prepare features on CPU. Validation
keeps copies of resampled rows together. If no valid split exists, training
uses all rows without early stopping. RealMLP delegates training to pytabkit.

## Prediction benchmark

From the repository root, run the following command on a CUDA machine with
TabM and rtdl-revisiting-models installed. Use `--device cpu` for a CPU check.

```sh
python -m profiling.benchmark_neural_prediction_device --device cuda:0 --rows 10000
```

The script compares prediction paths using the same fitted network. It checks
numerical agreement before timing and reports latency and, on CUDA, peak
Torch memory allocation. These numbers measure prediction only. Record the
hardware, batch size and row count when comparing runs.
