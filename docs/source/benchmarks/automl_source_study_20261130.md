# Iterative source transfer to problematic AMLB tasks, 2026-11-30

User requests continued source-derived efficiency improvements and experiments
on problematic AMLB datasets. Closed screens, old STARTED stages and the failed
H21 fullfold7 pair remain closed. No shared/default/local model changes.

## Evidence and distinct mechanism

Dionis has historically expensive logit CV and invalid evaluations under the
measured tuning budget; fabert remains a problematic quality task. These are
existing campaign diagnoses, not newly selected tasks from outer-label analysis.
H37 showed constant pruning changes only .75% of fabert's raw feature width;
all700semantic trees stayed identical. Repeating cleanup cannot establish a
substantial quality mechanism. H34's small-budget search signal was synthetic,
not already a real-data or full-AMLB success.

AutoGluon pinned commit `64bd5b4b6631da65cadd77860a5b0dbee899f7f3` offers a
different numeric representation for linear models. Its
[LinearModel._select_continuous](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/models/lr/lr_model.py#L332)
selects features by absolute TRAIN skew, and
[_preprocess_train](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/models/lr/lr_model.py#L170)
uses median imputation plus QuantileTransformer(output_distribution='normal')
for those features, StandardScaler for ordinary continuous features.
[Default threshold](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/models/lr/hyperparameters/parameters.py#L29)
is0.99. The comment mentions power transforms but the actual code calls quantiles.
File SHA lr_model.py:
`82a8955fb3fef2cde30bfd7f4c784cbe27687e3bb87c4433549e555fd00d879a`;
parameters.py:
`567dc751052e9de1b70eae9078bdcdf111ee6a4a0936d38eaddb2d46a4b17b87`.

This changes linear decision geometry without expanding the feature matrix.
It may suppress useful magnitude information and can worsen quality; source
presence and historical public AMLB rankings do not establish its benefit.
No AutoGluon installation, code transplant or implicit framework default change.

Also inspected LightAutoML pinned2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a:
LinearFeatures retains ordinary numeric features and can append quantile-bin
encodings for features explicitly marked Numeric(discretization=True).
get_binned_data in pipelines/features/base.py and QuantileBinning in
transformers/numeric.py use max10bins by default. This is a separate additive
representation, not a claim every numeric column is binned automatically.
No such second candidate is yet admitted by H38's protocol.

## H38 prospective: one fixed skew-normalized linear candidate

Stage `skew-quantile-20261130`, Ruthenium. Reuse only the trusted retained raw
fabert task168910 outer-TRAIN fold6 frame7413x800 and its TRAIN targets. Verify
all18 H37 manifest entries before copying; frame SHA
`ad782296d101ef98b07affe6c4ddba1b5f370254341456df29bd06b72863e9b0`.
No OpenML reload, outer/test label access, new dataset/fold selection or old fit
rerun. These are new mandatory controls for a distinct representation experiment.

Fixed threefold StratifiedKFold(shuffle=True,random_state42), each4942fit/2471valid.
Six fresh sequential processes: standard0/1/2 then quantile0/1/2. Every feature
statistic learned from fit rows ONLY. Both sides median-impute (all-missing->0),
treat nonfinite input as missing and retain all columns. Control standard-scales
all numeric columns. Candidate normal-quantile transforms only FLOAT columns
with >2 observed distinct values and |pandas skew|>0.99. Integer/bool roles remain
standard-scaled. This explicit raw-schema adaptation is not full AutoGluon feature
metadata inference, and does not confuse raw columns with85 FEDOT inferred roles.
Quantiles=min1000/n_fit,subsample10000,seed104769 (no subsampling needed here).
Neither feature selection nor transform takes a target argument.

Both models LogisticRegression(C1,lbfgs,max_iter1000,tol1e-4,n_jobs8,seed104735).
No parameter sweep, warmstart, earlystop or booster ceiling. This is direct sklearn
TRAIN CV, not actual FEDOT API/composition/AMLB parent transport/full1h job.
Record per-cell preprocessing/fit/total time, actual solver iterations/convergence
warnings, fixed constructor params, learned medians/scales/skew/quantiles,
coefficients/intercepts, row IDs/labels/classes/probabilities and environment.

Gates fixed before main launch: sixvalid CV folds/finite normalized probabilities,
all solvers converge before1000iterations, at least one transformed feature per
candidatefold. Quality: meanloss<=.99baseline AND eachfold<=1.02baseline.
Efficiency: qualitygate AND summed measured candidate cell time<=1.25control.
Times are single-pair evidence, not statistically established speedup.
No strong-native superiority claim: this compares a linear model to itself,
not to old CatBoost/LightGBM CV with different fitting/preprocessing semantics.

Each measured cell<=45s; whole fresh process<=60s including imports/prediction/
serialization, with max5killgrace. Stage<=390s/external420s+5killgrace. One worker,
8native threads, host lock, no retries/extensions/threshold or fold additions.
First execution failure aborts, quality never stops the scheduled pair early.
Partial results remain partial; invalid CV is not infinite outer logloss.

Independent read-only auditor FIRST verifies all manifest hashes, recomputes
the exact split/fit-local scalar statistics and percentile arrays, reconstructs
validation transforms and logits from saved coefficients (no model fit/predict),
checks probability equality and independently recomputes logloss. Compare saved
audit excluding stage_seconds and verify actual processes absent. Do not patch
STARTED stage on failure; a new explanatory read-only audit is permitted.

Local2testsPASS1.66s and host2PASS28.35s: distinct synthetic120x7/seed104770,
target-free fit/schema handling, unseen/extreme values, preservation of integer/
binary roles, two actual linear fits, read-only probability reconstruction and
corruption rejection. Host artifacts retain original and deliberately corrupted
test JSON. Installed host sklearn1.6.1/pandas2.3.3/numpy1.24.2/scipy1.12.0; no installs.
No main fabert statistics/model fits before prospective commit/push and hash freeze.

A negative gate closes this fixed proposal. A positive gate supports separate
integration/confirmation planning, NOT automatic fullpair/default admission.
Any full AMLB pair needs its own concrete source change, resource/transport gates
and prospective protocol, with no reopening H21/fullfold7. Existing scheduler
remains deleted; no subagents, other-host jobs or VPN change.
