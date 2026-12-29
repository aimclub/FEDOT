# PR1467 follow-up: measured CV budget and prediction headroom

Current status (2026-12-01): User-authorized H43 full39x10 paired classification benchmark prepared; integration/preflight passed, main not launched yet. H42 TRAIN success remains separate. No default promotion or scheduler.

Experimental branch: `codex/pr1467-multiclass-quality`. Original PR and all
previous deployed code/results remain unchanged. No quality gain is claimed.

## Predeclared series (2026-11-10)

Stage on each host: `experiments/pr1467-diagnostics-20261109/budget-hypotheses-20261110`.
Runs are exclusive, immutable, and refuse to restart a STARTED directory.

1. Copper / Dionis0: regularization candidate `0bbb1fe5` versus measured-budget
   revision `6f05a1ae`. Same 1h8c harness, seed104729, tuning enabled, portfolio
   disabled. Test whether selected-graph CV timing prevents invalid initial
   and final tuner fitness. Skipping infeasible tuning is a valid timing fix,
   but not evidence of better predictions.
2. Ruthenium / Dionis0: measured-budget revision versus the additional native
   prediction-headroom change (full immutable commits in each run's
   `source.commit`). For single-output classification with >=100 classes,
   automatically injected native boosting limits use 65% rather than 90% of
   the unchanged pipeline fit deadline. Explicit node limits are preserved.
   Hypothesis: model conversion/train prediction can finish after native
   training stops. Risk: fewer trees reduce quality. Compare actual iterations,
   failed CV folds, graphs, probabilities, logloss and total time.
3. Dysprosium / Covertype3: train-only fixed five-node graph factorial ablation.
   Cross both previously selected parameter sets with explicit LightGBM leaf
   Hessian 0.001 / 1.0, at seeds42 and104732 (eight fits). Same inner stratified
   80/20 split within the OpenML outer training data. This separates parameter
   selection from the Hessian change without accessing outer-test labels.
   It is NOT a full FEDOT run or an AutoMLBenchmark score. Each model gets an
   explicit seed; stochastic execution and hardware can still affect timings.

The first Covertype preparation stopped before any fit because OpenML marks
its binary indicator columns as categorical. Preserve that FAILED run. A new
stage `budget-hypotheses-probe-v2-20261110` explicitly accepts these columns
only after checking that their outer-training values are numeric 0/1. No
encoder is fitted; all factorial cells share this representation. The full
AMLB runs on copper/ruthenium are unaffected and must not be restarted.

Implementation verification before launch: 44 local tests passed (budget,
LightGBM, multiclass headroom and native-limit restoration); 16 budget tests
passed separately in each of the three server environments. The immutable
full-run headroom candidate is `caddb242d09f64151ecc52f369240da7b9406923`.

## Timing implementation

GOLEM `individual.metadata['computation_time_in_seconds']` measures the whole
CV, including preprocessing and predictions. Match valid history individuals
by exact graph descriptive ID and use the largest observed per-fold time.
Do not use `Pipeline.computation_time`, which stores minutes and excludes parts
of evaluation. Reserve estimated full-data refit separately; budget initial
CV, an in-flight trial and final CV with 30% headroom. Try three then two folds;
skip tuning if neither fits. Unmeasured/small graphs retain the old policy.

This estimate is not a hard overall deadline: slower tuned parameters and
prediction overhead must still be checked against the 3600-second job limit.

## Acceptance / next steps

Validate source commits, matching data/seed/resource settings, finite and
normalized probabilities, independently recomputed logloss and <=3600s job
and training time. Record failures, not only completed scores. New trials may
follow only after checking the current runs and specifying a new hypothesis;
do not duplicate active work. Promote changes only after paired evidence and
additional folds, not a single favorable result. Stop exhausted hypotheses.

## Interim inspection: 2026-11-10, 16:07 UTC

All three queues were checked against live processes, not only marker files.
No jobs were restarted and deployed code was not edited.

### Dionis on ruthenium: measured-budget control completed

Revision `6f05a1ae`, fold0, seed104729: independently recomputed outer-test
logloss **0.8051071883477428**, job **1097.1 s**, training **917.9 s**.
All 41,619 rows / 355 probability columns were finite, in [0,1], with maximum
normalization error 8.44e-15. The recomputed loss matches the printed score.
Prediction SHA-256:
`c00140cbedd1ce23935c0be53b1cb419e0997ef71cc5ee30f26066753e06b59f`.
Harness and vendored tuner hashes still match the preceding report.

This is **not evidence that the measured-CV budgeting change improved quality**:
the initial LightGBM fit took 584.1 s, estimated five-fold cost was 2920.6 s,
and composition was skipped. Tuning was also skipped with zero estimated
remaining allocation. Final full-data fitting exceeded its 324-second cap;
FEDOT restored the fitted initial `scaling -> lgbm` assumption. There was no
selected-graph evolutionary CV timing for the new policy to consume.
The headroom candidate started at 16:04:06 UTC and is still running.

On copper the regularized control is still in composition. Its initial fit
took 367.6 s; its LightGBM CV fit subsequently exceeded 324 s. The difference
in initial fit duration across hosts changes whether composition runs at all;
cross-host score differences cannot isolate a code change.

### Covertype fixed-graph probe: partial results only

Seven of eight fits had printed results by this inspection; the last fit
was still running and no COMPLETE marker existed. Completed matched cells:

| Seed | Frozen parameter source | Hessian 0.001 inner loss | Hessian 1.0 inner loss |
| --- | --- | ---: | ---: |
| 42 | Earlier baseline | 0.3026504446866336 | 0.3021077789025798 |
| 42 | Earlier candidate | 0.16129716838365343 | 0.16287027659432696 |
| 104732 | Earlier baseline | 0.30240434047870385 | 0.30280942387032667 |

For seed42 the parameter-set effect is much larger than the Hessian effect;
changing only Hessian slightly helps the baseline set but hurts the candidate
set. Do not attribute the earlier 51% full-run difference to regularization.
These losses are the diagnostic's inner holdout scores, not outer-test AMLB
scores. The runner checked finite, bounded, normalized probabilities before
printing each result. Unlike full AMLB runs, this probe does not save its
probability arrays, so these partial losses have not been independently
recomputed from prediction artifacts. Wait for all eight cells before
summarizing the factorial result or deciding the next experiment.

## Completed follow-ups and next hypotheses: 16:25 UTC

### Headroom pair: no quality gain

The ruthenium candidate completed with independently recomputed logloss
**0.8051071883489818**, 1034.9 s job / 892.6 s training. All 41,619 x 355
probabilities pass finite/range/normalization checks (maximum error 8.44e-15).
Prediction SHA-256:
`ba685f7df7cc0521205a10b768ecdf4a20104ca6625892560b5a221b6c4d3353`.
Loss differs from its paired control by only 1.24e-12. Both skip composition
and tuning, both hit the 324 s final-refit cap and return their initial LGBM.
The shorter duration alone does not establish a speed improvement.

### Completed fixed-graph factorial

All eight fits completed; parameter dictionaries were independently checked
to differ only in leaf Hessian within each seed/source pair. The last cell
(candidate parameters, seed104732, Hessian1) has inner loss
**0.16285091880539448**, versus **0.16392230968462296** at Hessian0.001.
Mean loss over the two seeds: baseline/candidate parameter sets
**0.3025273926 / 0.1626097390** at Hessian0.001 and
**0.3024586014 / 0.1628605977** at Hessian1. Parameter selection dominates in
this train-only diagnostic; the Hessian effect is small and inconsistent.
JSON SHA-256: `51b046f9c2baffad337ee777f3fc85fd114d31e93cd93a16096ac486b4e14324`.
Raw probabilities were not saved by this completed version; no claim of
independent probability-level recomputation is made for this probe.

### Next bounded series (predeclared)

- Ruthenium, stage `remaining-refit-20261110`, Dionis0: one new candidate
  using `final_fit_use_remaining_time=true`, compared with the just-completed
  caddb242 headroom control. Do not rerun that control. The new flag is opt-in,
  default false; preserves the CV cap, uses elapsed wall time since API.fit
  began, and reserves 5% of the API budget (minimum 5 s) for post-fit work.
  The full AMLB 3600 s limit is unchanged. Hypothesis: the full-data fit can
  finish when allowed to use otherwise idle budget. Record actual refit
  success, graph, quality and total runtime; require another fold if promising.
- Dysprosium, stage `covertype-components-20261110`: six fixed-graph train-only
  fits, seed42, Hessian0.001 throughout. Two complete frozen parameter sets
  plus four one-operation swaps (catboost/xgboost/lgbm/logit) into baseline.
  No new parameter search. Hypothesis: isolate which parameter block drives
  the earlier effect before proposing a general search-space change. Save
  each probability array and labels for independent score recomputation.
- Copper: leave the existing baseline/candidate budget queue running.

Original PR, old archives and finished artifacts remain untouched.

Both new series use immutable revision
`95d90fdc64f8827f759471f5e70a8651daa48251`, archive SHA-256
`dc0006103566b267f238adbe24176a2422e6e85e65e0848ab97e02fd4302e880`.
Local checks: 15 final-refit/fallback tests, 28 budget/preparation tests and
one component-probe test passed (the groups overlap). On each new host,
10 focused tests passed before launch. The minimal archive omits package
initializers for examples, so the probe test was explicitly loaded from its
frozen file path to avoid the installed examples package shadowing it.
No deployed model source was changed for this test correction.
Ruthenium launched candidate-only at about 16:33 UTC; dysprosium launched
the component queue after its preceding factorial had completed.

## Interim validation: 16:47 UTC

Copper's regularized control completed: independently recomputed logloss
**0.8345753647977304**, job **2897.3 s**, training **2840.5 s**. All
41,619 x 355 probabilities were finite, in [0,1], maximum normalization error
1.12e-15. Its prediction SHA-256 is the same as the earlier logit runs:
`fe9a30a51d06f27d13bdedec8a9a26d8e1eb9fae5cf16e43abb0bc442668bace`.
The chosen graph is scaling/logit; tuning was skipped. Copper's measured-CV
candidate started at 16:34:22 UTC and is still composing; no paired conclusion
is available yet.

Ruthenium's remaining-refit run is still active. The harness recorded
`final_fit_use_remaining_time='true'` and the API log explicitly allocated
**2512.1 seconds** to final refit at 16:43:21 UTC. The 324 s CV cap was not
changed. This verifies activation of the intended policy, not refit success
or a quality improvement; those remain pending.

Four completed Covertype component cells were independently recomputed from
their saved NPZ probabilities and identical validation labels (104,583 rows,
7 classes). All passed finite/range/normalization checks; maximum row-sum
error was 6.67e-16. The remaining two cells are still pending.

| Parameter source | Independently recomputed inner logloss |
| --- | ---: |
| Baseline | 0.3026504446866336 |
| All candidate blocks | 0.16129716838364516 |
| Only CatBoost block replaced | 0.30011858740622166 |
| Only XGBoost block replaced | 0.31586872331841176 |

Probability NPZ SHA-256, in the same order:

- `f00e8167124aab0432ebfce3c28d4630d52732fe066bc500bbb05512f4c5eb75`
- `167af842c0dee10d2bf69f4ba533432da419bc87d3ad20f0787dbdf4993aa2d0`
- `c90838dbd7fb753c7223fd9f6e2273f62f645cf76aca9d0439bc86274e14ff96`
- `839bdf148b8d48ad24c8300c8f5adcafd14202d8be6eb87d648e55a6bb7320e2`

Neither the CatBoost-only nor XGBoost-only replacement explains the large
all-block effect. Wait for LightGBM/logit cells before identifying a driver;
these are still train-only diagnostics, not full AutoML benchmark gains.
No new experiment was launched during this inspection: all three servers
have active work, and the outstanding results determine the next hypothesis.

## Completed refit/component checks: 17:08 UTC

Ruthenium's opt-in remaining-budget refit completed without fallback. The log
allocates 2512.1 s at 16:43:21 and reports `Final pipeline was fitted` at
16:55:41, with the same scaling/LightGBM graph. Independently recomputed
Dionis0 outer loss is **0.8021429238192925**, versus the same-host completed
control **0.8051071883489818** (0.368% lower). Job/training time increased
from 1034.9/892.6 s to **1427.1/1306.8 s**, both within 3600 s. The harness
recorded the true flag; all 41,619 x 355 probabilities are finite, bounded,
normalized (maximum error 8.44e-15). Prediction SHA-256:
`3e2f203ceb3706a34acadbd5a511769899de997c8db0b0cce3c2e57fa68253b6`.
This supports successful full refit on one fold, not general quality gain.

All six Covertype component cells are COMPLETE. Independent recomputation
of the last two saved arrays gives **0.16127422159206897** for LightGBM-only
replacement (148.99 s) and **0.3017539731968004** for logit-only replacement
(152.26 s). All cells have identical validation labels and pass probability
checks, maximum row-sum error 6.67e-16. Parameter dictionaries were checked:
each swap changes exactly the named operation and uses its candidate block.
Thus the LightGBM block accounts for the large effect in this fixed-graph
train-only probe. Neither a specific LightGBM parameter nor a general search
policy is yet established. JSON SHA-256:
`eba53b40f0c5f47fc41a5be0039436725c7f1983ffaacc3921f0cc1d4ce3da80`.
Last two probability SHA-256 values:

- `7d8ae36ed2e34916da1b9f62bf8a577840c90631c005b9b1a29b1bbfc82c2d5c`
- `eb3b4469077c9d3ffc90c8905c29139f584db12ac1eef19ed178c16d46a9e4c1`

Copper's measured-budget candidate remains active; do not duplicate it.

### Next bounded tests (declared before launch)

- Ruthenium, new stage `remaining-refit-fold1-20261110`: Dionis fold1,
  sequential baseline/candidate with **identical model source 95d90fdc**;
  only candidate enables `final_fit_use_remaining_time=true`. Same 1h8c
  settings, seed104730. Baseline retains the default false flag. Require
  independent score checks, successful refit, no fallback and <=3600 s;
  record any runtime-dependent search differences rather than attributing
  every score change to refit. No fold0 control is rerun.
- Dysprosium, new stage `covertype-lgbm-parameters-20261110`: nine train-only
  fixed-graph fits, unchanged seed42/Hessian0.001/inner split. Controls are
  the frozen baseline and baseline with the full candidate LightGBM block.
  Seven one-parameter replacements are learning_rate, num_leaves,
  min_data_in_leaf, colsample_bytree, reg_alpha, reg_lambda and subsample.
  All other blocks stay baseline; save each probability array. Hypothesis:
  the larger learning rate helps the fixed 100-tree horizon, but test all
  changed fields before selecting a cause or range. This is not a search
  space change and never evaluates outer-test labels.

No general defaults or original PR code are changed by these new tests.

Both new queues launched at **17:12:32 UTC**, after confirming the preceding
queues and benchmark processes had exited. Ruthenium's immutable model is
`95d90fdc64f8827f759471f5e70a8651daa48251` for both variants (archive SHA
`dc0006103566b267f238adbe24176a2422e6e85e65e0848ab97e02fd4302e880`).
Dysprosium's diagnostic revision is `113a8dc0c7ae17554fcf6f00f83e71cfbdada27a`
(archive SHA `b4bdccaa60169ea4df14dae96dd2857b42329035a0aca4d206f4dd618a0cf51d`);
its FEDOT model source is unchanged from 95d90fdc. Archive hashes and LF
shell syntax were checked before launch. Fifteen focused local tests passed;
remote preflight passed 10 tests on ruthenium and 12 on dysprosium, explicitly
loading the diagnostic module by path to avoid installed-package shadowing.
No model defaults were changed in the new diagnostic revision.

## Interim inspection: 17:26 UTC

### Copper measured-budget pair completed: no prediction gain

Both variants are COMPLETE and no benchmark process remains. Candidate
`6f05a1ae` has independently recomputed outer-test loss
**0.8345753647977304**, job **2903.3 s**, training **2849.3 s**. Its
41,619 x 355 probabilities pass finite/range/normalization checks (maximum
error 1.12e-15), and the prediction file is byte-identical to the control:
`fe9a30a51d06f27d13bdedec8a9a26d8e1eb9fae5cf16e43abb0bc442668bace`.
Control job/training time was 2897.3/2840.5 s. No quality or speed improvement
is established by this pair.

The candidate did exercise the measured-budget branch. At 17:19:04 it logged
**193.4 s per fold**, **135.5 s available for tuning**, **485.3 s refit reserve**,
then skipped infeasible tuning rather than evaluating invalid tuner fitness.
Initial LightGBM again hit the 324 s CV cap; scaling/logit had finite CV loss
0.85957458, was selected, and completed final refit. Composition consumed
37.398 minutes, leaving insufficient time for useful tuning. This pair does
not show recovery of the earlier infinite-fitness tuning case: both variants
skipped tuning, and neither tested a completed measured-budget tuning trial.

Audit limitation: no serialized optimization history was saved by the frozen
runner. The candidate run and stage contain no history artifact, so exact
history-individual/graph-ID matching and its metadata duration cannot be
independently reconstructed from artifacts. The log proves activation, and
source/tests check matching logic, but these are not a substitute for the
missing history. The **future-run** shell runner now requests the existing
harness `_save_artifacts=info` facility to save history. No active/deployed
runner is edited, and no completed run is repeated just to add artifacts.

### Covertype parameter ablation: five of nine cells checked

All five completed cells were independently recomputed from saved NPZ files;
validation labels are identical (104,583 rows, seven classes), finite/range/
normalization checks pass, and each named single-field variant changes only
that field. All other model blocks, seeds and Hessian are identical.

| Variant | Inner logloss | Fit + prediction (s) |
| --- | ---: | ---: |
| Baseline | 0.3026504446866336 | 154.62 |
| Full LightGBM block | 0.16127422159202612 | 152.33 |
| Only learning_rate: 0.02981574 -> 0.11400404 | 0.21095839154652385 | 149.80 |
| Only num_leaves: 166 -> 252 | 0.2729749987622811 | 161.04 |
| Only min_data_in_leaf: 10 -> 93 | 0.3035219087028718 | 153.83 |

Learning rate is a substantial contributor, but alone does not reproduce the
full block's effect. Wait for the remaining four fields before selecting a
range or testing interactions. These remain train-only diagnostics, not full
AutoML scores. NPZ SHA-256, in row order:

- `f00e8167124aab0432ebfce3c28d4630d52732fe066bc500bbb05512f4c5eb75`
- `aed65e95c86bcda85f7c8a4a21e92edf0b7a6885faebf9a4042454793ec477c5`
- `87717991022d01678543b14165748c721f63a53aed66827de23886bdec75e322`
- `38541d6eab3967b5219755397d388b66b8660cbdda48a3e6f74e9064a7ff9bf4`
- `bbb80079011a1e0bea0ba78d0bf980608ff37385fd81f382d2539c656831ef0f`

Ruthenium fold1 baseline remains active; its initial fit took 558.3 s and it
skipped composition/tuning, like fold0. No paired fold1 score is available.
Copper is free, but no new expensive run is started before the outstanding
parameter/refit evidence determines a justified next test.

## Parameter ablation completed: 17:46 UTC

All nine Covertype cells are COMPLETE and the probe process has exited.
All NPZ probabilities and labels were independently checked; all single-field
parameter controls are exact. The last four inner losses are:

- colsample_bytree only: **0.28814437112154057**, 159.38 s;
- reg_alpha only: **0.3029925662822302**, 156.01 s;
- reg_lambda only: **0.3020101001475171**, 153.19 s;
- subsample only: **0.3026504446866336**, 153.16 s.

Subsample-only predictions are byte-identical to baseline. In these frozen
parameters bagging_fraction is also explicitly set; the isolated subsample
change therefore should not be assumed to control effective row sampling.
Learning rate contributes the largest single-field improvement, with leaves
and feature fraction also helping. No single replacement reaches the full
LightGBM block's loss; do not assume independent/additive effects.
This is one inner split of outer fold3, not a general AMLB improvement.

Final JSON SHA-256:
`c7046e04fc387398b6be71ddbf081ad4c28e3875784f8da3fe9cf0f250ba0c45`.
Last four NPZ SHA-256, in the above order:

- `ec4ad56761fd6ff012b3b0a0f5ed3d6ce0ed3374de8247514469ae29beb062db`
- `559663518926b20eb60f1707141bcf492824be1bfb8f3629d23123200f936390`
- `756a967b16534c6750caac0bea62c36322162e3cfe4dc7748af57a51fcfaaab2`
- `f00e8167124aab0432ebfce3c28d4630d52732fe066bc500bbb05512f4c5eb75`

Ruthenium fold1 baseline is COMPLETE: independently recomputed loss
**0.8207629887502289**, job **1045.0 s**, training **892.5 s**. The 41,619 x355
probabilities are finite, bounded, normalized (max error 8.66e-15); SHA-256
`597358e8f5d04b6185d61b94ecad5946924587566d0b72355084d721162281d6`.
Like fold0, final fit exceeded 324 s and fell back to the initial LGBM.
The remaining-refit candidate started at 17:30:20 UTC and is still running;
there is no completed fold1 pair yet.

### Next bounded hypothesis: learning rate versus tree horizon

Dysprosium, new stage `covertype-lr-horizon-20261110`, same train-only fold3
and seed42/Hessian0.001: eight fixed-graph fits. Cross learning rates
**0.029815738804900536 (exact baseline), 0.06, 0.10, 0.15** with explicit
**100 / 400 trees**. All other parameters and the inner split remain baseline.
Save probabilities plus actual fitted-round/best-iteration metadata.
Hypothesis: some of the learning-rate effect reflects underfitting at the
fixed 100-tree horizon. This distinguishes allowing more rounds from simply
raising learning rate, and tests a small prespecified range rather than a
general default change. Check runtime as well as loss. No outer-test labels
enter this test; require another fold before proposing a search policy.
No model source or active ruthenium runner is changed. Copper remains free
for the subsequent fold/control once this bounded range check is available.

The horizon queue uses diagnostic revision
`6e0037bfc891b3309c37eef12227572781dbba72` (FEDOT model code unchanged), archive
SHA-256 `4788466a800d6fd7ecfdc6dced7e4502ad1adec05b86d7182b6577490621a4f9`.
Six current probe tests passed locally, including a real LightGBM pipeline
round-count check; the three preparation tests also passed. All nine passed
on dysprosium before launching. The initial preflight collection failed
because the installed examples package shadowed the preparation module;
both diagnostic modules were then loaded by their exact frozen paths.
Both preflight logs are retained; no deployed source was edited and no
training run was repeated. The queue was launched after confirming that the
preceding probe and all benchmark processes on dysprosium had exited.

## Second refit fold and partial horizon check: 18:06 UTC

Ruthenium's Dionis1 pair is COMPLETE, with no remaining benchmark process.
Candidate loss independently recomputed from predictions is
**0.8093934665168628**, versus **0.8207629887502289** for baseline (1.385%
lower). Job/training time is **1476.1/1342.1 s**, versus 1045.0/892.5 s.
All 41,619 x355 probabilities are finite, bounded and normalized (max error
8.66e-15). Candidate prediction SHA-256:
`7a1b3b5686380332edb211768055cbcbae82c305aaf416696a54f7c93e932c3c`.
The harness flag was true. Initial fit took 546.3 s; both variants skipped
composition and tuning. The candidate allocated 2523.5 s to final refit at
17:40:12, finished it at 17:53:19, and retained scaling/LightGBM with no
fallback. Thus the refit mechanism and modest quality benefit replicate on
two Dionis folds on this host, at increased runtime. This is not evidence of
a general multi-dataset gain or behavior after expensive composition.

Five of eight horizon cells on dysprosium have been independently checked
from NPZ: identical validation labels, finite/range/normalization pass, only
learning_rate/n_estimators differ, requested and fitted parameters agree.
All five models selected the last allowed iteration.

| Learning rate | Trees | Inner logloss | Fit + prediction (s) |
| --- | ---: | ---: | ---: |
| 0.029815738804900536 | 100 | 0.3026504446866336 | 158.14 |
| 0.06 | 100 | 0.2517127128261797 | 159.24 |
| 0.10 | 100 | 0.21875727484530932 | 156.37 |
| 0.15 | 100 | 0.19356271699303704 | 156.57 |
| 0.029815738804900536 | 400 | 0.19274855201231036 | 203.93 |

The baseline learning rate improves substantially with more trees, supporting
underfitting at the 100-tree horizon. The remaining three 400-tree cells are
still pending; do not select a policy from this partial grid.
NPZ SHA-256, in row order:

- `f00e8167124aab0432ebfce3c28d4630d52732fe066bc500bbb05512f4c5eb75`
- `bd324f379edf64ee76437ab137108d213c1dba509b32d9cecfc693f0ce197cd0`
- `65efd55ee66682ec79cbe4d99bd1b0371523e13e3f66e6aafc8e7b1db516ff4d`
- `6b3d10cc3a73bb133d65cb9fa263b7651652433251415d6ece68b39dcce25157`
- `dd79e5b5680f38d908ee2dc021eaf5454ec241710800d6adfd4f8232b24dcb5c`

### Next bounded refit check (declared before launch)

Copper, new stage `remaining-refit-fold2-20261110`: Dionis fold2,
seed104731, sequential baseline/candidate under unchanged 1h8c conditions.
Both use identical FEDOT source (model unchanged from 95d90fdc); only the
candidate enables remaining-time final refit. Both request history artifacts
using the newer diagnostic runner. Hypothesis: a refit policy that works when
composition is skipped also stays within budget and avoids harmful fallback
after search. Copper previously ran composition on fold0, but this is not
guaranteed for fold2; inspect actual execution before attributing an effect.
Compare the new same-host pair only, not copper versus ruthenium as an
ablation. No old control is repeated. Ruthenium is free for the subsequent
Covertype validation when its complete range check is available.

The new copper pair uses identical source revision
`44262616ed4b84178a8d5ff779043fb7a7362ebe`, with no FEDOT model-code diff from
95d90fdc. Archive SHA-256:
`b866d7f4b043590e18f41762920e286c2415506185c0ff0f65e82fbdfafeca4a`.
Nine final-refit tests passed locally and on copper; shell syntax, archive
hash, harness and pinned tuner hashes were verified. The queue was launched
after checking that no benchmark/probe/queue process was active on copper.
The completed ruthenium fold1 pair's truth rows and class-column order were
also explicitly compared and match for all 41,619 predictions.

## Horizon grid completed: 18:26 UTC

All eight cells are COMPLETE; no probe process remains. Independent NPZ
recomputation confirms the remaining 400-tree losses:

| Learning rate | Inner logloss | Fit + prediction (s) |
| --- | ---: | ---: |
| 0.06 | 0.15657376978545082 | 197.94 |
| 0.10 | 0.14689176235612272 | 201.88 |
| 0.15 | 0.14587823529584684 | 200.95 |

All eight share identical validation labels, have finite/bounded/normalized
probabilities, and differ only in learning_rate/n_estimators. Fitted rounds
and best iteration equal the requested 100 or 400 in every cell. The effect
is not solely a preference for a higher learning rate: allowing more trees
helps at every tested rate. This supports underfitting at the 100-tree limit
for this graph and split, but does not establish a safe general runtime or
default. In particular, increasing initial-model cost can change FEDOT's
composition/tuning decisions, as already observed on Dionis.

Full JSON SHA-256:
`eb7bfa4ea1974f2e0f8bc9ca4b8a78f700d9e1b13b76647e6ce45dd557fc6c24`.
Last three NPZ SHA-256, in row order:

- `5230a46d98cac5cb678a22a2b5d0886d41f67450ad5b198efa8857b61ba8f0cc`
- `1b8b597e72b2c456833ddcf8c4f0187a462072f11b680461b83d18840dbc60b7`
- `bc2afa6134e2b6c845126ef43b0e38e02d5865c4e1a3d21e1d27a5cdbcb04f8a`

### Prespecified additional-fold confirmation

Dysprosium, new stage `covertype-horizon-fold4-20261110`, four train-only fits
on outer-training **fold4**. Keep the original frozen baseline graph and all
other parameters from fold3's logged graph (no new tuning). Cross the exact
baseline rate 0.029815738804900536 / **0.10** with **100 / 400** trees, seed42,
Hessian0.001, same inner split policy. Rate0.10 is a standard interior value
with a loss close to 0.15 at 400 trees; do not chase the grid's smallest loss.
This tests both main changes and their interaction on another fold, while
saving probabilities and actual iteration metadata. It is still not an
outer-test score or independent multi-dataset evidence. Training folds overlap
as usual in cross-validation; treat this as replication, not a fresh dataset.
The runner now accepts an explicit preparation fold and validates task/fold/
split/cell count before marking COMPLETE. Previous deployed runners and all
old results remain unchanged. Full end-to-end budget/regression checks are
still required before any model-default or search-space proposal.

Copper's Dionis2 baseline is still active; its sequential candidate remains
queued. No active or STARTED job is restarted.

The fold4 probe uses immutable diagnostic revision
`17f6cb6aa97b8126490cd7591affa460ff32d93b`, FEDOT model unchanged from
95d90fdc. Archive SHA-256:
`233a48e5f88075a72e67c74c7d98bc01f9909abc644e8a198e1294a079dc56d4`.
Ten focused tests passed locally and on dysprosium before launch, including
the four-cell controls and real LightGBM round metadata. The archive hash
and LF shell syntax were checked. The command uses `confirm 4` explicitly.
Copper's harness confirms `_save_artifacts='info'`; initial fit took 383.2 s
and composition was entered, unlike the earlier ruthenium refit pairs.

## Additional-fold confirmation and next end-to-end test: 18:50 UTC

Dysprosium's fold4 confirmation is COMPLETE, with no remaining probe process.
All four saved NPZ files were independently recomputed: identical 104,583
validation labels / seven classes, finite values in [0,1], maximum row-sum
error 6.67e-16. Only the declared learning rate and tree count differ.
Requested rounds, fitted rounds and best iteration agree in all four cells.

| Learning rate | Trees | Inner logloss | Fit + prediction (s) |
| --- | ---: | ---: | ---: |
| 0.029815738804900536 | 100 | 0.302819962108981 | 161.46 |
| 0.10 | 100 | 0.2193775165508452 | 163.58 |
| 0.029815738804900536 | 400 | 0.19196571955887998 | 205.23 |
| 0.10 | 400 | 0.14631012443572525 | 203.37 |

JSON SHA-256: `0ca9474ca6f8ba221b2c3372e16b5210d68c868071f41e5ca541aa2c401c2776`.
NPZ SHA-256, in table order:

- `0fc9a9a644257626ed7b4048ced83c24e352b9773b9cee3a1e0ca90f469debdd`
- `b972a19de42831cfaeaacdca75cc3bbe56e9f7f6d0b31e428121b0f55acda3bd`
- `3e41510cf49ecb81283646001f9de9eb5d5039105e6c58354ad8de3c8e290dde`
- `aefebc87a7fdc6ac8da72da5f30e7840b5ca6fefd8b5ea238d7075b6aa784e8b`

This replicates the underfitting mechanism on another overlapping training
fold, not a full AutoML or multi-dataset improvement. The frozen five-node
graph and Hessian0.001 also differ from the next full-run search setting.

### Predeclared bounded end-to-end series

Stage `lgbm-horizon-e2e-20261110`: one sequential baseline/candidate pair on
each of two free hosts, **Covertype fold4 / large on dysprosium**, and
**fabert fold4 / small on ruthenium**. Copper's active Dionis2 pair is left
untouched. Identical new source revisions for baseline/candidate; the only
variant is an opt-in operation-default overlay setting classification LGBM
`n_estimators=400` instead of the library default100. Learning rate is NOT
overridden (the native default is already0.1; tuning remains free to sample
it). Early stopping30, native deadlines, multiclass Hessian policy, search
space, API budget and final-refit defaultfalse remain identical. Explicit
node parameters still override defaults. LGBM regression is unchanged.

This is an experiment profile, not a change to general defaults. The sparse
profile `examples/advanced/lgbm_400_defaults.json` is activated only by the
absolute-path environment variable `FEDOT_OPERATION_DEFAULTS_OVERLAY`,
inherited by framework/worker processes. Invalid profiles fail loudly;
cached built-in defaults are never mutated. The future runner clears any
ambient overlay for baseline, enables the frozen profile only for candidate,
and records path, hash and effective defaults in environment.txt. Existing
deployed runners/sources are not edited.

Hypothesis: a longer horizon improves end-to-end Covertype loss without
exceeding the one-hour budget; fabert screens for search/runtime regressions
on another multiclass task. Increased initial-fit cost may instead suppress
composition/tuning, or native deadlines may prevent400 rounds. Either is
a valid negative finding. Do not attribute differences solely to tree count
if graph selection or sampled tuning proposals diverge. Retain full history,
inspect graph/parameters, initial time, CV failures, final fallback and actual
round metadata where artifacts expose it. Independently check predictions,
paired labels/classes and both job/training duration <=3600s. All four runs
use 1h8c, seed104733, portfoliofalse, best_quality, tuningtrue, sequential,
n_jobs8, `_save_artifacts=info`. No prior run is repeated. This screening pair
is insufficient to promote a general default or update original PR1467.

The two new pairs use identical immutable source revision
`30142fca3293be94125505a6dbe590c380631a3c` for baseline and candidate.
Archive SHA-256:
`50a04a8d911beb8f69b22067d656b94134d9f826e0727a3d93d5f1dbd9ae6f36`.
Forty-seven focused local tests passed; 42 tests passed separately on each
new server, including worker inheritance of the overlay, explicit-parameter
precedence, unchanged regression defaults, multiclass regularization and
native time limits. Archive, harness and vendor hashes were verified.
The initial ruthenium preparation rejected the proposed medium suite before
creating the stage or any STARTED run: fabert belongs to small. The corrected
suite is recorded above; no training was attempted or repeated for medium.
Dysprosium's queue launched at **18:53:47 UTC**, ruthenium's at
**18:54:11 UTC**, after checking no preceding benchmark/probe/queue process
was active. Each has a new STARTED baseline and an exclusive queue; candidate
waits for baseline. Copper's original Dionis2 baseline is still active at
18:54 UTC and has not been restarted or changed.

## Copper fold2 control verified; history provenance issue: 19:10 UTC

Copper baseline `44262616` is COMPLETE. Independent batched recomputation
gives outer-test logloss **0.8521750855647503**, job **2965.2 s**, training
**2904.1 s**. All 41,619 x355 probabilities are finite, in [0,1], normalized
(maximum row-sum error 8.89e-16); labels and class order are valid. The score
matches the scoreboard to its printed precision. Prediction SHA-256:
`7920d079098d2720c7a06e2aec126d120e17ab51d5c7c6ae9a6db3a9960b8d7e`.
SHA-256 of UTF-8 truth labels joined with a trailing newline per row:
`76e725fac8908419462d93a20509cfb696333a57d9198c06581fd392b68c55f1`.

Composition evaluated both initial graphs with finite fitness: scaling/LGBM
CV loss1.0774162188759064, scaling/logit0.8575016046202981. No infinite tuner
fitness was produced: tuning was skipped as infeasible. Selected scaling/logit
completed final refit at18:59:27 without fallback. The log contains a
`multiprocessing.resource_tracker` cleanup KeyError for a loky semaphore;
the job nevertheless completed and saved valid predictions. Do not describe
the log as entirely error-free or interpret this cleanup warning as a fit
timeout. Candidate automatically started **19:00:02 UTC**. Its harness true
flag is confirmed; initial fit took398.7s and composition started19:07:52.
There is no completed same-fold pair yet.

### Exact selected graph matched, but shared metadata contaminates other graphs

Saved `info/Dionis/2/history.json` SHA-256:
`21f35fa8907f43ffa7ded6ede575bd370d32ef56d6cbd0e926e09a3ef40d4839`.
The selected graph's operations, parameters and edges match `_tuning_result`
and final_choices individual `a70ecd85-dc81-4a33-abaa-391c1d2945ba` exactly.
Its recorded CV duration925.1078804610297s /5 = **185.02157609220595s/fold**,
agreeing with the logged185.0. The log independently brackets logit evaluation
at18:40:12.556--18:55:37.439 (924.883s, excluding dispatcher overhead).
Measured tuning allocation74.3s and refit reserve498.2s led to skipping tuning.

However, LGBM's separate history individual has the **same duration and
evaluation timestamp**. Its own log brackets evaluation at
18:17:35.811--18:40:12.305 (1356.494s), not925.1s. A read-only in-memory
reproduction against the pinned server GOLEM confirms the cause:
`EvoGraphOptimizer` creates individuals using the same
`requirements.static_individual_metadata` dictionary; `Individual` retains
that reference and `set_evaluation_result` updates it in place. Giving two
such individuals10s and20s evaluations makes BOTH report20s and also writes
20s into the static template. Mutation/crossover constructors also reuse the
template. Individual source SHA-256:
`7b0d1de39ad586774883025bc1c690ac1539634a9f71b43a249a059c123af527`.

Thus exact graph matching alone does not establish duration provenance in
these frozen runs. Here the chosen logit happened to be evaluated last, so
its measured cost is corroborated independently; LGBM's metadata is wrong.
For all subsequent active results, compare selected-graph timing with log
boundaries and flag shared/colliding metadata. Do not retrospectively repair
history files or claim the earlier runs are all affected in the same way.
The existing unit tests for exact-ID matching did not cover shared metadata.

Potential next correction, after evaluating the current pairs: isolate
individual metadata when applying evaluation results (copy-on-write instead
of mutating the shared static template), with regression tests for initial
population, later offspring, sequential/parallel evaluation and serialized
history. Any GOLEM correction must use a NEW immutable isolated vendor copy,
record its hash and retain the existing vendor for all active runs; no global
monkeypatch or in-place deployed fix. First prove the bookkeeping correction
with cheap tests before deciding whether another full paired run is needed.
No new training or deployed-code change was made during this inspection.

### Horizon screening pairs remain active

Ruthenium fabert4 baseline initial fit76.7s, composition entered18:56:36.
Dysprosium Covertype4 baseline initial fit218.8s; composition was skipped
(five-fold estimate1094.0s), but tuning started with two folds, a513s trial
cap and683s search allowance. These are execution-path observations, not
quality results. Both candidates remain queued. The shape of the Covertype
end-to-end search is already different from the frozen five-node train-only
probe, reinforcing why its inner losses are not full AMLB improvements.

## Horizon control completed on Covertype: 19:28 UTC

Dysprosium baseline Covertype4 (`30142fca`, no defaults overlay) is COMPLETE.
Independent recomputation yields outer-test logloss **0.1587776834879601**,
job **1888.0 s**, training **1855.8 s**. All58,101 x7 probabilities are finite,
bounded and normalized (maximum error6.67e-16); class columns are ordered
1--7 and all truth/predicted labels are valid. Both durations are below3600s.
Prediction SHA-256:
`c46072f3ed6b7dda5c7e73d2ad3d94713b621351782eef41b8c220efcb6dacce`.
Truth-label SHA-256 (UTF-8, newline after each label):
`ec782fe1951ad22a62bf3c8fac5fd70e26850addd7c79be9b190add3e711c684`.

Although composition was skipped, tuning did run on the initial five-node
stack `scaling -> (catboost, xgboost, lgbm) -> logit`. Two trials completed.
History fitness values and independently bracketed log durations are:

| Evaluation | CV logloss | Log-bracketed duration (s) |
| --- | ---: | ---: |
| Initial graph | 0.3290292773165658 | 304.127 |
| Trial0 | 0.23356965076812622 | 332.043 |
| Trial1 | 0.19756742384484072 | 342.108 |
| Final check | 0.19756742452165307 | 338.434 |

All evaluations finished within the513s evaluation cap, with no invalid/inf
fitness. Final refit succeeded at19:25:42 without fallback (about211s after
tuning finished). A loky semaphore cleanup KeyError appears in the resource
tracker; as in the copper control, it did not prevent valid completed output.

Saved history SHA-256:
`eea41dfc18f141f066ec1e333b378a1449d33b4f41d6ceb7d9c9903e5c7f3316`.
The final result individual `16013ca6-16a9-41f5-8dd9-b60e77fb6b1d`
matches `_tuning_result` in graph structure/parameters; all final operation
parameters also match the final-graph log. Chosen LGBM learning_rate is
0.13925650312807544, num_leaves253, min_data_in_leaf80; logit C7.023524726465261.
These are new tuning proposals, not the frozen train-only graph parameters.
The four tuner records have distinct timestamps and **no**
`computation_time_in_seconds`; do not manufacture those durations from the
history or conflate tuner records with the shared evolutionary metadata bug.
There was no measured selected-graph composition-CV branch on this run.

Candidate automatically STARTED at **19:25:56 UTC**; the queue and benchmark
process are live. Its environment records the isolated overlay and effective
`n_estimators=400`; profile SHA-256:
`3707fa7def594cdefa9dfb27c82a941390259edfd9ad2ab774f868848e5781a0`.
This confirms configuration, not400 fitted rounds or a completed improvement;
inspect the candidate's graph/model evidence when available. Neither the
baseline's score nor earlier train-only losses establish the paired effect.

Copper's Dionis2 candidate remains in composition; ruthenium's fabert4
baseline is still active. No jobs were restarted, no deployed code/results
were edited and no additional series was launched. The monitoring log's
96.7% disk-use number was checked against the actual run/tmp filesystem:
`/var/essdata` is74% used with about249TiB available, not out of space.

## Refit pair complete; horizon transport failure: 19:50 UTC

### Dionis2: no prediction benefit after composition

Copper's remaining-refit candidate is COMPLETE. Independent outer loss is
**0.8521750855647503**, job **2895.4s**, training **2844.1s**, compared with
baseline2965.2/2904.1s and exactly the same loss. Prediction bytes are identical
to baseline (SHA `7920d079098d2720c7a06e2aec126d120e17ab51d5c7c6ae9a6db3a9960b8d7e`).
All41,619 x355 probabilities pass finite/range/normalization checks; paired
truth rows and class-column order were explicitly compared and match.

The true flag was recorded by the harness and actually allocated447.4s for
final refit at19:44:57.957. Scaling/logit finished at19:48:31.419, about213.5s
later, with no fallback. Baseline also completed this graph within its324s
cap. Both entered composition, selected the same logit graph and skipped
infeasible tuning. Thus the opt-in policy remained within the overall budget
after search but produced **no quality gain on this fold**. The shorter job
does not by itself establish a speed benefit; composition timings differed.
The earlier two skipped-composition Dionis folds retain their modest gains,
not a general improvement claim.

Candidate history SHA:
`64dd04f7920463a9259fb31861edc8967a0af2263418fc489c490789762c3929`.
The selected scaling/logit graph matches history `_tuning_result`; finite
CV losses are1.094133081717849 (LGBM) and0.8575016046202981 (logit).
Logit metadata859.7470227302983s /5 gives171.9s/fold, tuning97.3s and
refit reserve518.3s. LGBM again shares the same overwritten metadata, so its
stored duration is not an independent measurement. No tuner evaluation ran.

### fabert4 control: finite test score despite invalid tuner fitness

Ruthenium baseline is COMPLETE: independently recomputed loss
**1.1099874516424617**, job **3207.8s**, training **3180.8s**. Its824 x7
probabilities are finite, bounded, normalized (max error4.45e-16).
Prediction SHA: `da53cdb4280aa9286adff3b273eadd9ed43d375f33ea64b426c159f5ddfcf39f`.
Truth-label SHA: `61442115986144bf7a15d1f8b4709d8927047e047270f9d336a0fa9ca9db40c5`.
History SHA: `51ebd98e14d4a7ac745d39707bf4ee7f1e290acb399d9fd8d2d5c58456a467f1`.
Final scaling/CatBoost fit succeeded at19:48:08, with the untuned parameters.

Here shared metadata contaminates the **selected** graph, unlike the copper
logit case. Evolution explicitly reduced CV from5 to3 folds. Selected CatBoost
UID `ba3e8ff1-f902-4f8c-9f78-7d470f2e3f42` has finite fitness0.8871864530763364;
its actual logged CV ran19:02:16.769--19:04:28.409 (**131.640s**). Its history
instead contains64.26434571295977s, timestamp19:18:27.180862, shared by all
eight initial individuals. That duration belongs to the last XGBoost
evaluation (log63.980s plus dispatcher overhead). Exact selected graph and
parameters match, but the associated duration is wrong.

The measured branch used21.4s/fold and an84s tuning-evaluation cap, whereas
the selected graph's observed three-fold CV cost was131.6s. Initial tuner
fitness, all recorded trial fitnesses and final-check fitness were invalid/
infinite with evaluation timeouts. This directly links corrupted duration
provenance to an undersized cap; it is not infinite outer-test logloss and
does not establish that metadata isolation alone will fix every timeout.
Candidate automatically STARTED at **19:48:21 UTC**; do not repeat it.

### Invalid horizon ablation: the profile never reached framework execution

The experiment's environment checks were insufficient. On BOTH dysprosium
and ruthenium, read-only inspection of just the relevant environment keys
confirms `FEDOT_OPERATION_DEFAULTS_OVERLAY` is present in runbenchmark.py
but **absent in the actual frameworks/FEDOT/exec.py process**. No secrets
or unrelated environment values were printed. The frozen
`frameworks/shared/caller.py::run_in_venv` builds an explicit environment from
its retained-variable list; the new profile variable is not retained.
PYTHONPATH is forwarded, explaining why source revision checks still passed.

Caller SHA: `44d71531e311ebe29f8975ef1bd8d44330b6a4fc6820192cb30c84869eed0aea`.
FEDOT harness __init__.py SHA:
`497587c2e49990e8c244efdbb2c75683907649f0ffa522653dc1373ac582c4e9`.
These hashes match on both hosts. Covertype candidate's actual initial graph
contains no n_estimators override and its initial CV loss0.32902927736895277
is effectively identical to baseline0.3290292773165658. Its tuning proposals
already differ; any eventual score difference is **not evidence for400 trees**.
Treat these completed/active runs as same-model repeats for variability,
not as the intended100-vs400 ablation. Preserve their artifacts and markers.

The worker-inheritance unit test used an ordinary subprocess inheriting the
parent environment, not AMLB's sanitized subprocess boundary. Passing those
tests and logging400 before launch did not prove application inside training.
The future correction must explicitly pass the profile via run_in_venv's
`options.env` or extend its retained-variable list **without dropping the
existing retained variables**. Use only a new isolated harness copy, pin/hash
it, and test through the actual sanitized launcher with a cheap child probe
that checks imported FEDOT path, effective node defaults and model constructor
before any new full run. Do not patch active harnesses, sources or queues.

No new expensive series was launched. Copper is now available, but the
remaining horizon-labelled repeats are still active. Finish their audits,
then validate metadata isolation and profile transport before deciding on
the next bounded experiment. Original PR1467 and general defaults remain
unchanged; neither problem has been patched in deployed code.

## Covertype repeat audited; fabert still active: 20:10 UTC

Dysprosium's horizon-labelled candidate is COMPLETE, and its queue/framework
processes have exited. Its immutable source remains `30142fca`; the caller,
FEDOT harness exec.py and GOLEM individual.py hashes still match the recorded
frozen versions. Copper is also idle with both Dionis2 runs COMPLETE. The
first process-list shell command returned status1 on these idle hosts because
grep found no matching processes, not because a benchmark failed; the
dysprosium absence was subsequently confirmed by a successful Python/ps check.
Ruthenium's candidate fabert4 remains active in composition (generation1 at
20:05:44), with the original queue, runbenchmark and framework exec processes.
No active or STARTED run was restarted and no deployed artifact was edited.

### Independently validated Covertype repeat

Candidate outer-test logloss is **0.32656395269926863**, versus baseline
**0.1587776834879601**. Job/training times are **1893.9/1866.8s**, versus
1888.0/1855.8s; both remain below3600s. All58,101 x7 probabilities are finite,
within [0,1], normalized (maximum error6.67e-16), and all truth/predicted labels
are valid. Paired truth rows and probability-column ordering1--7 explicitly
match. Recomputed loss agrees with the printed scoreboard within1e-5.

- Prediction SHA: `58c4e1061a129081e16b37e6cea3c757a4d92197723ceffe5da3681c0f1dd30f`.
- Truth SHA: `ec782fe1951ad22a62bf3c8fac5fd70e26850addd7c79be9b190add3e711c684`.
- History SHA: `8aaeef0aa4f4d738d885240e497f725e28f39db747de6c329113cc30d344f9ad`.

This is **not a400-tree regression**: the already-confirmed sanitized-env
transport failure means the intended overlay never reached training. Treat
the pair as same-configuration repeats with different sampled hyperparameters,
not as an operation-default ablation. Its large score spread reinforces the
need to control/record proposal variability before attributing quality changes.

Composition was skipped. Tuning used two folds, a529s evaluation cap and706s
search allowance; both trials and the final check completed with finite CV
fitness, without evaluation timeouts. Durations below come from matching log
start/end boundaries, not nonexistent computation-time fields in tuner history:

| Evaluation | Evaluated CV logloss | Log-bracketed duration (s) |
| --- | ---: | ---: |
| Initial graph | 0.32902927736895277 | 314.075 |
| Trial0 | 0.33708520970456035 | 345.895 |
| Trial1 | 0.3478314082476658 | 337.279 |
| Final check of trial0 | 0.33708520970456035 | 344.618 |

Both proposals were worse than the initial graph. At19:54:30.618 the tuner
explicitly returned its initial graph. The last history individual
`d877245c-140c-4e6f-869f-4da73135ad2a` therefore stores the **returned initial
graph and its original fitness0.32902927736895277**, not the just-evaluated
trial0 fitness. The pinned tuner's final-check source confirms this intended
recording behavior; it is not the shared evolutionary-metadata corruption.
Canonical operation/parameter/edge signatures match the first individual,
the last individual and `_tuning_result`; final graph log parameters agree.
The returned graph is the untuned five-node stack, with no n_estimators400
override. Trial0/1 LGBM rates were0.0157005068/0.0346223973, unlike the control's
selected0.1392565031; those trial parameters were not retained.

Final full-data refit succeeded at19:57:56.051, about205.4s after tuning ended.
There was no refit-timeout fallback: rejection of worse tuned parameters is
a separate, successful quality check. A loky resource-tracker cleanup KeyError
appears again, but the run completed and saved valid predictions.

### Next action remains gated by the outstanding audit

Do not launch another full run merely because copper and dysprosium are free.
Finish the active fabert repeat first. Then implement the already-motivated
metadata copy-on-write and explicit overlay transport corrections only in new
isolated, hashed vendor/harness artifacts. Require cheap initial/offspring,
sequential/parallel/serialization metadata tests and an actual sanitized
run_in_venv child probe before declaring the next bounded paired series.
Neither correction is implemented or deployed in this inspection. General
defaults and original PR1467 remain unchanged.

## Live fabert repeat: 20:27 UTC

Ruthenium candidate remains STARTED, with its original queue, benchmark and
framework processes alive. There is no COMPLETE/FAILED marker, prediction
file or serialized history yet. Source is still `30142fca`. Copper and
dysprosium have both COMPLETE pairs and no benchmark/probe/queue process.
No new run or deployed-code change was made during this inspection.

The fabert initial fit took80.2s; evolutionary CV was explicitly reduced from
five to three folds. Composition ended at20:13:06 after22.385min. The selected
scaling/CatBoost graph had finite CV loss0.8871864530763364 and independently
bracketed CV duration **127.762s** (19:56:11.353--19:58:19.115).
Nevertheless, the measured branch logged **21.5s/fold**,1712.3s available for
tuning and104.3s refit reserve, allocating **84s per three-fold evaluation**
and1544s search. The last evolutionary LGBM evaluation took64.340s, consistent
with the erroneous21.5s/fold scale, not with selected CatBoost's own timing.
Confirm exact metadata sharing/graph matching in the saved history after
completion; a matching timing scale alone is not proof of dictionary identity.

At20:26:05 the tuner progress counter reached seven trials with best loss inf;
initial fitness was also inf. The log contains timeout exceptions for the
initial evaluation and all seven completed trial proposals. The occasional
exception text saying only1--7seconds is not the configured overall CV cap:
the API explicitly allocated84s, and the initial tuner evaluation spanned
about97.3s including work around the timed fit. Do not report these partial
CV failures as infinite outer-test loss or a failed completed job. Final
refit, predictions and total budget compliance remain pending.

The existing recurring monitor is retained. Finish this audit before the
planned isolated metadata/transport corrections and any new full series;
there is no reason to restart the active job or fill idle hosts prematurely.

## Final fabert audit and isolated runtime corrections: 20:55 UTC

The last fabert4 repeat is COMPLETE and its queue/framework processes exited.
Independent loss is **1.1099874516424617**; predictions are byte-identical to
baseline (`da53cdb4280aa9286adff3b273eadd9ed43d375f33ea64b426c159f5ddfcf39f`).
All824 x7 probabilities are finite/bounded/normalized (4.45e-16 maximum error),
paired labels and class order0--6 match. Job/training time **3262.3/3235.9s**
is within3600s, versus baseline3207.8/3180.8s. Untuned scaling/CatBoost full
refit succeeded at20:43:06, without a refit-timeout fallback. Tuning returned
the initial graph after invalid initial/trial/final evaluations: sixteen
recorded trial proposals have invalid fitness, not infinite outer-test loss.

History SHA: `0546c821e3f68c54eb3e14ce4066429fb63cff3a47d04533c6424b05249638a9`.
Exact selected graph match UID `f6ae887d-b095-41ed-b4f0-ab268b2cef61` has
CV0.8871864530763364 but metadata64.58492215164006s, timestamp20:13:05.637538,
shared by all11 recorded evolutionary individuals. This belongs to the last
LGBM evaluation, not selected CatBoost's127.762s. The saved artifact therefore
confirms the earlier timing-provenance diagnosis on this repeat too.

### Cheap correction checks (no training)

Diagnostic source `50dc0a9db483b85e00edcabbe4233b534e19d8fe`, archive SHA
`0ed267eff40c7efdecdf658dd88c118dc2b27a9eb79bf7d0ecbe9943c8f0d178`, is tested
in NEW ruthenium stage `runtime-contracts-20261110`. General FEDOT defaults,
all previous archives, shared vendor/harness and original PR remain unchanged.

- GOLEM patch replaces in-place metadata.update with a new merged dictionary
  when applying GraphEvalResult. Static fields are retained; evaluation values
  take precedence. This isolates top-level timing keys, not arbitrary nested
  mutable metadata supplied by callers. No runtime monkeypatch is installed.
- AMLB patch changes only FEDOT's tabular adapter to pass the opt-in overlay
  through options.env. The shared caller and all retained-variable defaults
  are unchanged. Timeseries and explicit node-parameter precedence are intact.
- Seven metadata tests pass locally and on the isolated server vendor: shared
  initial template, real mutation/crossover offspring constructors, spawned
  evaluation results applied in the parent, history serialization, invalid
  evaluation/retry, and fitness-only graph updates. On the old local vendor,
  six tests fail for the reproduced corruption and the unchanged fitness-only
  contract passes. Thirty-six local budget/refit/overlay regression tests pass.
- Two real sanitized-boundary tests pass in benchmark-venv: tabular adapter ->
  actual run_in_venv -> real framework-python child, with only training script
  replaced by a no-fit constructor probe. Imported FEDOT path is checked;
  native/profile constructors are100/400, explicit23 wins, regression defaults
  are unchanged, TMPDIR/XDG_CACHE_HOME survive, unrelated sentinel is filtered.
  Against the old harness, profile-off passes and profile-on fails precisely
  because the overlay is absent in the child. This negative control reproduces
  the actual missed boundary, unlike the old ordinary-subprocess test.

New individual.py SHA:
`1d4f11ca785b4cb60f33d717db08c649104054b5fabeab41771085309ff61cb0`.
New FEDOT harness __init__.py SHA:
`96dcc35e61a13c0f35c1d9b551e7bfd27992c280d1eb29b73af69e353ae14c2c`.
Unchanged caller SHA remains44d71531; unchanged exec.py remains3b8958e4.
The harness input has mixed CRLF/LF; ordinary git apply --check refused it,
then --ignore-space-change --check passed and applied only to the new copy.
The patch archive was not rewritten. The first combined server preflight had
7 passes/2 import failures because framework-venv lacks openml; the transport
tests then passed in benchmark-venv. Original failure logs are retained and
no dependencies were installed. A local negative-control collection initially
put site-packages before the standard library, exposing a stale typing module;
correcting only PYTHONPATH produced the six expected assertion failures above.

### Next bounded full series (declared before launch)

1. Ruthenium `metadata-cow-fold5-20261110`, fabert5/small, seed104734: identical
   FEDOT source, native100 trees, corrected isolated transport on BOTH sides,
   final-refit flag false. Baseline uses an immutable copy of original vendor;
   candidate differs only by metadata copy-on-write. Hypothesis: selected CV
   timing retains its own provenance and gives feasible initial tuner fitness
   instead of the demonstrated84s cap. Check actual log/history timing, cap,
   trial failures, successful refit, predictions and <=3600s. Valid bookkeeping
   does not guarantee every proposal finishes or quality improves.
2. Dysprosium `horizon-transport-fold5-20261110`, Covertype5/large, seed104734:
   both sides use corrected metadata and transport; only candidate enables
   the400-tree profile. Native learning rate, tuning space, Hessian, deadlines,
   final-refit false and all other settings remain unchanged. This is the
   first valid full-run horizon screen, not a rerun/repair of fold4. Verify400
   in actual initial graph and framework environment; constructor evidence
   alone is not evidence that400 rounds were fitted under early stopping.

Both are sequential1h8c pairs, portfoliofalse/best_quality/tuningtrue/n_jobs8,
historyinfo. New runner isolated mode requires a pre-launch runtime hash
manifest and records it for each run; overlays now fail fast in shared mode.
Use the same frozen source for each pair, record its commit/archive before
launch, and run the cheap contracts on each prepared host. No STARTED directory
is reused. Interpret differing search graphs/proposals as end-to-end policy
effects, not fixed-parameter ablations. Copper stays free; no additional
regression dataset/default promotion is justified until these screens finish.

Both new queues STARTED their baseline at **20:58:53 UTC**, after read-only
process checks found no preceding benchmark/probe/queue. Each variant uses
identical FEDOT source revision **9009ca2e337a7ab5845df3f65e8bb0db36d63a75**,
archive SHA `084561f058e7006b999e1207d94c9ccdd16f58435b12417fb8410809885e081d`.
FEDOT model files have no diff from30142fca. Seven metadata and two actual
sanitized-launcher tests passed separately on each prepared host before
launch. Full Python-source hash maps confirmed the sole harness difference
from original is FEDOT/__init__.py; vendor baseline/candidate differ only in
individual.py on ruthenium, and are identical patched copies on dysprosium.

Runtime manifest SHA-256:

- Ruthenium: `6fd39401424cddeae4f964d6a9c3225954aa3ccc42b51d5e5b647753b40ba006`.
- Dysprosium: `5f99fb5eab769fc75ff63cd70d653dded97c9fe5273621fc6a7f152c3d1621d2`.

The frozen runner's ninth argument is `isolated`; eighth is `none` for the
metadata pair and `lgbm400` for the horizon pair. Queue and STARTED markers
are confirmed; each candidate waits sequentially for its baseline. Do not
duplicate these jobs. Actual candidate training activation and full-run
outcomes remain pending; preflight constructor tests are not fitted-round or
quality evidence. Copper is intentionally idle.

## First live inspection of isolated pairs: 21:07 UTC

Both original baseline queues, benchmark and framework processes are alive;
neither baseline has COMPLETE/FAILED yet, and candidates have not STARTED.
All seven entries in each runtime manifest verify against the frozen files.
No predictions or history artifacts are available yet. Copper remains idle.
No jobs were restarted, additional series launched or deployed sources edited.

Ruthenium fabert5 initial fit took89.6s. Composition began at21:01:22.996,
with CV reduced5->3,1296s composition allocation and778s per-candidate cap.
The selected graph and metadata-based tuning allowance are not known yet.
Dysprosium Covertype5 initial fit took212.5s; composition was skipped based
on a1062.527195s five-fold estimate. Tuning began at21:05:07.748 with two
folds,526s per evaluation and701s search, reserving time for final CV.
These are baseline execution-path observations, not evidence of either
candidate correction or a quality effect. Continue the existing monitor;
do not duplicate the waiting candidates or infer400-tree activation early.

## Isolated controls still running: 21:28 UTC

Both original baseline queue/benchmark/framework processes were confirmed
alive at21:26; candidates have no STARTED marker. At21:28 neither run has
COMPLETE/FAILED, predictions or saved history. All seven runtime manifest
entries on each host still match the predeclared hashes. No new launches,
restarts, source/runtime changes or old-result edits were performed.

Ruthenium fabert5 composition finished at21:23:26.769 (22.06min), selecting
scaling/CatBoost with CV loss0.8644510262049153. The measured branch reports
22.1s/fold,1710.2s tuning allocation and116.4s refit reserve; the tuner uses
three folds,86s/evaluation and1538s search. Initial tuner fitness is invalid
after a timeout; the next two proposals also time out by21:28:19.199. This
is not an outer-test loss or a completed failed job.

Timing provenance still needs the saved history and selected UID: the log
contains TWO CatBoost evaluations with that same fitness, not just one.
The first brackets21:06:56.483--21:08:55.409 (118.926s, logged n_jobs=-1);
the later brackets21:17:52.263--21:18:55.919 (63.656s, logged n_jobs=8).
The final evolutionary evaluation is RF at21:22:20.041--21:23:26.138
(66.097s), consistent with the reported approximately66.3s CV estimate.
Do not assign the first CatBoost duration to the selected individual from
fitness alone, or claim that copy-on-write will necessarily remove these
timeouts. Audit exact graph/parameters, UID and evaluation/cache context
after history is saved; the candidate has not run yet.

Dysprosium Covertype5 baseline completed tuning at21:27:24.814 and entered
final full-data fitting; final-fit success and outer predictions are pending.
All four logged CV evaluations are finite and below the526s cap:

| Evaluation | CV logloss | Log-bracket duration (s) |
| --- | ---: | ---: |
| Initial | 0.3353285206128941 | 311.038 |
| Trial0 | 0.20333203650236442 | 353.542 |
| Trial1 | 0.2796287465369989 | 337.208 |
| Final check | 0.2033320365023361 | 334.689 |

The tuner returned the five-node tuned stack, with logit C0.9748076242284924
and LGBM learning_rate0.056851279175165234 / num_leaves227. These are baseline
observations, not400-tree evidence. Wait for the existing sequential candidate
and verify its actual framework environment and initial graph before calling
the intended horizon intervention active. Full fitted-round evidence remains
distinct from an n_estimators setting. Copper remains intentionally unused.

## Covertype5 control audited; real profile activation: 21:49 UTC

Dysprosium baseline is COMPLETE; the original sequential queue started its
candidate at **21:31:09 UTC**. Candidate benchmark PID1191404 and actual
framework exec PID1191461 were confirmed alive at21:46. Read-only inspection
of only PYTHONPATH and FEDOT_OPERATION_DEFAULTS_OVERLAY confirms the latter
now reaches the actual exec process, pointing to this stage's candidate
profile. The initial CV graph at21:39:22.088 explicitly contains LGBM
`n_estimators:400`; the completed initial evaluation and trial0 retain it.
This validates transport/graph activation, unlike the old fold4 repeats.
It does not establish400 fitted rounds or an outer-test quality improvement.

### Independently checked baseline

- Logloss **0.1761394325581716**, job1899.3s, training1869.9s; both under3600s.
  Score info is empty and rounded scoreboard agrees within1e-5.
- Predictions have58101 rows and seven lexical class columns1..7. All
  probabilities are finite and in[0,1], all truth/predicted labels belong to
  those classes, maximum normalization error6.661338147750939e-16.
- Prediction SHA:
  `74321ae9697349451cfb4607cbe5b8b77abaee51730fd81fc519fb926d4936a9`.
  Truth SHA (UTF8 label plus newline for each row):
  `b4ecdd526e018e62d82d4bb954575ba0b8fae3771e51aec566ebbc6eedf4b940`.
- History SHA:
  `5b36521885d4db12a911c7533c75bf3e1c05d3824a66c65d8f17527024f54b9d`.
  Final UID635cd00c-d417-43da-a37c-48dfcbeae53e exactly matches trial0 and
  _tuning_result in canonical graph structure, parameters and edges. Both
  final tuner and final pipeline log parameter dictionaries also match.
  All four tuner entries have distinct evaluation timestamps and finite
  fitness; none contains computation_time_in_seconds. Durations in the
  preceding section come from log brackets, not evolutionary metadata.
- Final pipeline fitted successfully at21:30:54.841,209.733s after model
  generation finished. No refit-timeout fallback. A loky cleanup KeyError
  occurred, but the job completed with valid predictions; it is not a fit
  failure. Saved artifacts contain history/info, not a fitted-model pickle.

### Live candidates and remaining checks

Covertype candidate initial fit is logged as238.7s versus baseline212.5s;
composition is skipped with five-fold estimate1193.587745s (baseline
1062.527195s). Tuning still runs on two folds, now471s/evaluation and628s
search versus526/701. Initial CV loss0.2277421901954615 completed in338.715s
(21:39:22.088--21:45:00.803); trial0 is running. Thus search has not been
disabled, but its allowance is smaller. Its sampled parameters differ from
baseline: eventual outer comparison will be an end-to-end policy screen,
not a fixed-parameter tree-count effect. Predictions, paired truth/class
order, final fit, actual fitted-round evidence and total budget remain pending.

Ruthenium fabert5 baseline is still ACTIVE at21:49, with the original queue,
benchmark and framework processes alive; candidate has not STARTED. Initial
tuner fitness and14 completed proposals remain invalid/timeout (bestinf at
21:48:10.829). This is not infinite outer-test loss or a terminal job failure.
No predictions/history are available yet; retain the selected-duration
ambiguity documented above until UID/graph/cache provenance can be audited.

All seven runtime entries on both hosts, and each started run's copied
manifest, verify against the predeclared hashes at21:49. Sources remain
9009ca2e on both sides. Only reports changed during this pass: no new jobs,
restarts, archive/result edits, deployed/shared-runtime patches or PR changes.
Continue the existing queues; no additional full series before these results.

## Completed horizon screen and fabert control audit: 22:12 UTC

### Covertype5: valid activation, negative end-to-end screen

Both runs in dysprosium horizon-transport-fold5-20261110 are COMPLETE, with
no matching queue/benchmark/framework processes remaining at22:06. Candidate
predictions were independently recomputed and explicitly paired with baseline:
identical58101 truth rows and CSV column order, classes1..7; finite probabilities
in[0,1], maximum row-sum error6.661338147750939e-16. Score info is empty and
rounded scoreboard agrees within1e-5.

| Variant | Independent outer logloss | Job (s) | Training (s) |
| --- | ---: | ---: | ---: |
| Baseline native100 | 0.1761394325581716 | 1899.3 | 1869.9 |
| Candidate opt-in400 | 0.20113041208684942 | 1769.5 | 1693.5 |

Candidate outer loss is **14.188% higher** on this fold. Both budgets pass,
but this screen does not justify a general400-tree default. Search remained
enabled, with its allowance reduced701->628s and completed proposals2->1.
Sampled/selected parameters differ: baseline retains its tuned stack, whereas
candidate returns the initial stack because its single proposal is worse.
Do not attribute the entire loss difference to fixed-parameter tree count or
interpret the shorter job as a general speed improvement.

Candidate CV: initial0.2277421901954615/338.715s; trial0
0.22919309078613564/391.568s; final check of trial0
0.22932524571838148/382.450s. All are finite and below471s. The final history
UID99873727-ec0e-4f32-8a5e-d77937fca9bf records the RETURNED initial graph and
fitness0.2277421901954615, not the rejected final-check fitness. Canonical
parameters/edges match initial history and _tuning_result; final tuner and
final-pipeline log parameters match too. This is the intended tuner recording
contract, not evolutionary metadata corruption.

Actual400 activation is supported by the previously inspected framework env,
initial/final graph settings, and now explicit LGBM log messages
"Did not meet early stopping. Best iteration is: [400]" during the initial
CV first fold (between21:41:02.545 and21:41:30.330), trial0 first fold and
its final-check first fold. Baseline initial CV first fold reports[100].
These demonstrate fitted400 rounds for those CV fits. Missing terminal
messages on other folds/full-data refit, and absence of a model pickle, mean
their exact fitted-round counts remain unproven; do not extrapolate the
observed count to every fit or rerun merely to recover that artifact.

Candidate final pipeline fitted at22:01:46.541,230.870s after model generation;
no refit-timeout fallback. A loky cleanup KeyError is not a fit failure.
Candidate prediction SHA:
`bf05da80cda83f9e37b33ddb4475b0312550b8985cb1c1e1a73b706c7d8b44cf`.
Paired truth SHA remains
`b4ecdd526e018e62d82d4bb954575ba0b8fae3771e51aec566ebbc6eedf4b940`.
Candidate history SHA:
`4f2623cfea35a42d604c4963120e8ca51b202800131d0493ce0ba52a39d64c49`.

### Fabert5 baseline complete; metadata candidate active

Ruthenium baseline independently checks at logloss **1.0498586672813428**,
job3224.2s/training3198.1s,824x7 probabilities, lexical classes0..6, all finite
and in[0,1], maximum row-sum error4.440892098500626e-16. Labels are valid,
score info is empty, rounded score agrees, and both budgets pass. Final
untuned CatBoost refit succeeds at21:52:59.375 (87.820s after model generation),
without fallback. Initial tuner fitness, all15 proposals and final check are
invalid/timeout; these are not an infinite outer-test loss. A cleanup KeyError
does not invalidate this completed job.

Prediction SHA:
`8cbeea281c764e353351bc742abcc425fd09ae592d26357dd6e623d535367d72`.
Truth SHA (UTF8 labels, newline each):
`25e85d1d17bd64c4f2285e704dbfcac8cb5be03e798928376d5fc8f6fb5648f6`.
History SHA:
`2477c7e4f6128aa2780d1a11b9852e6aebe1a33ef0aed56853ebb0b7cf600d33`.

Saved final_choices selects **80105052-e911-423a-b137-20e679d3a207**, native
generation0, no parent operator: the original initial-assumption CatBoost.
Its graph/parameters/edges match _tuning_result and final tuner/pipeline logs.
The later equal-fitness individual **e666f475-642e-44ad-99ad-44a239d4a756** is
a generation2 crossover offspring of that original and XGBoost, not the chosen
UID. Its63.656s evaluation has explicit prediction-cache HITs for both fit
and prediction on all three folds at21:18:05.994--21:18:55.832. Thus the
later duration is cache-assisted, not a second cold training-time measurement.
The initial CatBoost evaluation brackets118.926s as recorded above; saved
graphs now carry resolved n_jobs8, although the initial bracket logs -1.

All14 saved evolutionary individuals share the corrupt66.36177679151297s
and timestamp21:23:26.401946, consistent with the last RF evaluation
(66.097s log bracket), not the selected original's evaluation. Dividing that
overwritten time by3 gives22.1205922638s/fold, explaining the86s tuner cap.
Do not replace old history or treat cache-assisted CV as cold-fit cost.
Correct metadata alone still does not guarantee feasibility for all proposals.

The existing queue started the metadata-patched candidate at **21:53:13 UTC**.
At22:06 its benchmark PID1204129 and framework exec PID1204171 are alive;
PYTHONPATH points at stage-specific candidate vendor/source/harness and the
overlay is absent, as required. Initial89.8s, CV5->3; composition started
21:56:05.956 with1296s allocation/778s candidate cap. Saved candidate history,
selected timing/cap, tuning outcome and paired outer predictions are pending.

Both seven-entry runtime manifests reverified at22:06. No new jobs or code
changes were made. Two read-only audit processes briefly waited in filesystem
RPC I/O and subsequently completed; no benchmark was restarted. A fixed-line
log parser encountered interleaved timeout stderr on fabert; parsing only
named operation-parameter lines in the bounded final block then verified the
match without modifying any artifact. Await the remaining metadata screen
before deciding further bounded experiments; idle hosts remain unused.

## Metadata candidate enters tuning: 22:27 UTC

Ruthenium fabert5 candidate remains ACTIVE, with the original queue1201131,
benchmark1204129 and actual framework exec1204171 confirmed alive at22:26:47.
There is no COMPLETE/FAILED marker, prediction file or saved history yet.
All seven isolated runtime entries and the run manifest still match the
predeclared hashes; source.commit remains9009ca2e. No new run or patch was made.

Composition finished22:18:37.432 after22.52min. The tuner input is the same
native scaling/CatBoost graph with CV fitness0.8644510262049153. Its measured
branch now uses **51.7s/fold**,1681.9s tuning allocation and116.8s refit reserve,
giving three folds, **201s/evaluation** and1279s search. Baseline used the
corrupt22.1s/fold,86s/evaluation and1538s search.

Candidate's original CatBoost CV log brackets22:02:00.557--22:04:34.909
(154.352s). The approximately155.1s total implied by the rounded measured
value is consistent with that evaluation plus overhead, not with the last
RF's70.806s or the later cached CatBoost duplicate's81.296s. The duplicate
brackets22:16:03.324--22:17:24.620 and has explicit fit/predict cache HITs on
all three folds. This is encouraging timing-provenance evidence, but exact
selected UID/metadata/graph validation must wait for saved history; do not
infer it from equal fitness alone or substitute these log durations into old
history.

The unchanged budget helper takes the maximum valid duration over ALL exact
graph matches in history, not solely final_choices. The final audit must
therefore check each matching record and the maximum that drives the cap,
as well as the selected UID; a cheaper cached duplicate should not supersede
a preserved slower original measurement.

Initial tuner CV is now **finite0.8644510262049153**, completing at22:22:09.364
instead of baseline's invalid/inf initial fitness. Its wall-clock bracket
22:18:37.789--22:22:09.364 is211.575s, above the rounded201s evaluation cap;
do not report that it finished within201s. Timeout accounting/overhead and
the final full-job budget remain separate checks. Trial0, changing CatBoost
colsample_bylevel to0.40486423263023386, times out at22:25:42.104; trial1
starts22:25:42.452 and is still running at inspection. The correction has
not eliminated all tuning timeouts, and no outer-quality gain is known yet.

One unsuccessful evolutionary XGBoost proposal reports an unseen category
in column723 at22:11:52.846. The baseline already has the same error at
21:14:18.699; it is not a new COW regression or a failure of the selected
CatBoost model. No fix is applied to the active source. Continue this queue
until final refit, history, predictions and <=3600s job/train can be audited.
The completed negative Covertype horizon screen is unchanged; no additional
full series or general-default/PR promotion is justified in this pass.

## Final metadata audit and bounded-cycle closure: 22:52 UTC

Both fabert5 runs are COMPLETE. The candidate's probabilities are byte-identical
to baseline, with independently recomputed logloss **1.0498586672813428**.
Candidate job3073.6s/training3039.3s versus baseline3224.2s/3198.1s; all are
under3600s. Both824x7 files have identical truth rows and column order0..6,
finite probabilities in[0,1], maximum normalization error4.440892098500626e-16,
valid labels and empty score info. No outer-quality gain or general speed
improvement is claimed.

Candidate prediction SHA is the same as baseline:
`8cbeea281c764e353351bc742abcc425fd09ae592d26357dd6e623d535367d72`.
Paired truth SHA remains
`25e85d1d17bd64c4f2285e704dbfcac8cb5be03e798928376d5fc8f6fb5648f6`.
Candidate history SHA:
`9b4435800b3082a8f1a25d1e6fcf08fcd55bbc0fdd9ff135f141751133c45f16`.

### Timing provenance correction confirmed

All11 saved candidate evolutionary records retain distinct evaluation times,
unlike baseline's14 overwritten records. final_choices selects the original
CatBoost UID9557c4a7-50e7-4789-8c43-6d042e943a5e. Canonical nodes, parameters
and edges match the returned _tuning_result; both final tuner and final
pipeline log parameter dictionaries match. The two exact matching
evolutionary records are:

| Record | Metadata duration (s) | Evaluation timestamp | Log bracket (s) |
| --- | ---: | --- | ---: |
| Original CatBoost, UID9557c4a7 | 154.99696075357497 | 22:04:35.553634 | 154.352 |
| Cached duplicate, UID105ce4e3-a663-40b4-8ac2-a6760b08dd26 | 81.5695218546316 | 22:17:24.892809 | 81.296 |

The last RF has its own71.1148843113333s/timestamp22:18:36.007810, consistent
with70.806s in the log, and no longer overwrites either CatBoost record.
The unchanged maximum-over-exact-matches rule therefore gives
154.99696075357497/3 = **51.66565358452499s/fold** and evaluation allowance
1.3*154.99696075357497 = **201.49604897964747s** (logged201s). Tuner entries
without duration metadata do not enter this maximum. This confirms the COW
bookkeeping fix, not an improvement in final predictions.

### Remaining tuning limitations, not hidden successes

Initial tuner fitness is finite0.8644510262049153; its211.575s wall bracket
still exceeds the201.496s allowance. All five proposals and the final check
time out. The returned initial graph/fitness is stored in final history
UID7325861b-4f5d-4ea1-9098-6be4140b3d26; that finite stored fitness does NOT
mean the final re-evaluation succeeded. The log explicitly returns initial
because the obtained metric is None. Final full-data refit itself succeeds
at22:45:02.706,86.939s after model generation, without timeout fallback.
A loky cleanup KeyError remains a cleanup issue, not a completed-fit failure.

Read-only source inspection explains why this is not a hard wall-clock cap:
PipelineObjectiveEvaluate checks remaining evaluation time before each fold
and bounds its fit, but objective prediction and cleanup after the final fit
are not preempted by an enclosing evaluation deadline. COW does not change
that accounting, cache effects or the cost of new hyperparameters. Arbitrarily
raising the multiplier after seeing these timeouts would require a new
predeclared budget/regression study, not promotion of this screen.

### No-training regression and stopping decision

Added a cross-component regression in diagnostic test_runtime_contracts.py:
an original graph155s, cheaper same-graph cached duplicate81s, unrelated71s,
and invalid same-graph1000s must preserve155s as the budget source before
and after history serialization. It exercises real Individual evaluation
updates and the unchanged FEDOT budget helpers. All8 metadata tests pass
locally against the existing isolated patched vendor (individual SHA1d4f11ca).
The new test fails as intended against original vendor7b0d1de3: shared metadata
incorrectly turns the valid graph's per-fold cost into333.333s rather than
51.667s. The25 budget/measured-budget/final-refit tests also pass. No training,
dependency installation, vendor rewrite or remote-source change was required;
this new test was not inserted into any frozen source archive.

At22:50 read-only process checks found no matching benchmark/framework/queue
on copper, ruthenium or dysprosium. All predeclared bounded series are audited.
The current hypothesis cycle is exhausted: retain the isolated metadata and
transport correctness fixes, do not promote the negative400-tree screen,
and retain remaining-refit as opt-in with its existing limited Dionis evidence.
No broad defaults/search-space/PR1467 change is supported. This does not claim
all future research is exhausted; a new calibration or uncached-cost policy
would need its own train-only mechanism evidence and prospective protocol.
No further full-run intervention is selected for this cycle.

The existing recurring task
`fedot-budget-hypotheses-20261110-monitor-v1` was deleted after the final audit,
as requested when this bounded hypothesis set is exhausted. No duplicate
scheduler was created. All old archives, results, deployed/shared sources,
and user-untracked files remain intact; only this regression test and reports
changed in the closing pass.

## New user-authorized cycle: 2026-11-22

The November10 cycle remains closed. The user subsequently requested execution
of the six-direction improvement plan. Its prospective protocol, isolated
source/runtime manifests and live evidence are recorded in
[pr1467_followup_20261122.md](pr1467_followup_20261122.md).

New outer fold6 is used; no November10 job was repeated. H2 (simple initial
models) and H4 (OOF/blending/temperature) failed their train-only gates after
independent probability audits. H3 passed its train-only gate and its full
Covertype pair is active on Dysprosium; the H5 final-refit confirmation pair
is active on Copper. Fabert H1 is still in its paired training-only screen,
with H6's category-fit check queued behind it under the same exclusive host
lock. No general default/PR1467 change was made.

At12:48UTC H1's16 saved prediction artifacts passed independent audit, but
both policies exhausted all five proposals: the additional-proposal gate was
saturated and did not pass. No full H1/H2/H4 jobs. H6 reproduced the original
category-fit failure on fabert6 training data and the candidate fixed it;
independent admission plus21 host contracts and2 real transport tests passed.
Its prospectively frozen full pair is ready for launch under the existing
exclusive host lock. H3 baseline COMPLETE/independently loss.16127634533286989,
job1825.6/train1800.0s; candidate STARTED12:40:55. H5 remains active. Details,
hashes, limitations and failed preflight invocations are in the new study.
A single15-minute continuation task was subsequently created for this new
cycle, next12:55:09UTC at creation; delete after all pending audits, not now.

Subsequently H6 full baseline STARTED12:49:05 after protocol5d443572 push,
21+2 cheap tests and independent gate verification; actual isolated exec
1305996 confirmed. H5 control COMPLETE/independent loss.8555497437494369,
job2996.3/train2922.6s, valid41619x355 probabilities, native scaling/logit,
CV metadata921.3188s consistent with921.012s log boundaries. Tuning skipped,
final refit229.434s succeeded without fallback. H5 candidate STARTED12:46:25;
H3 candidate remains active. All pending comparisons are already queued;
do not launch another copy. Full details and fresh audit hashes are in the
new study's latest section. No paired candidate quality is claimed yet.

At12:56UTC the same three queues remain active; runtime manifests and actual
named environments verify. H3 candidate initial CV is finite.3329453387774629
in303.483s; trial0 explicitly uses horizon_profile0=(100,.1), with100 fitted
rounds logged for its first LightGBM fold. Other profiles and outer quality
are pending. H5 candidate initial379.1s completed and composition is active.
H6 baseline initial87.9s completed, composition5->3fold is active; candidate
has no STARTED. No restarts, new jobs or source changes. Continue waiting for
these existing comparisons; the single continuation task remains enabled.

At13:15UTC H3 is COMPLETE and independently paired-audited: Covertype6 loss
.16127634533286989 -> .17973857943837115 (11.4476% worse), job1825.6/1872.4s,
train1800.0/1847.3s, valid58101x7 probabilities, identical paired truth and
all CSV columns. Returned trial1 exact graph/params/edges and both final log
sections match; four finite CV evaluations, successful209.454s refit, no
fallback. Both candidate proposals chose profile0=(100,.1), so the longer
profiles were never sampled; this is a negative joint-policy screen, not a
fixed-tree causal comparison. Full hashes and limitations are in the new
study. Original queue finished13:12:40, matching processes absent.
H5 remains composing. H6 baseline composition completed13:14:14.845;
measured38.9s/fold ->3fold152s cap/1365s search,1668.3s tuning allocation,
114.3s refit reserve. Candidate still queued. Four directions closed, two
pending; retain the existing continuation task and do not launch new jobs.

Read-only13:26UTC: H5/H6 original processes remain active, all seven runtime
entries verified on all hosts. H5 candidate LGBM CV completed finite1.0599980594
in1348.295s; logit CV began13:16:44.783 and is active. Its actual TaskConfig
confirms remaining-refit=true. H6 BASELINE initial tuner fitness is inf and
three completed proposals retain bestinf; next started13:24:50.650. Initial
evaluation wall163.079s exceeds rounded152s allowance. This is not infinite
outer loss or finished failure; full budget/refit/predictions/history pending.
H6 candidate has no STARTED. H3 stays COMPLETE/idle. No new jobs or changes;
details and counting limitations are in the latest study section.

At13:47UTC H5 COMPLETE/audited: both Dionis6 losses.8555497437494369 with
byte-identical valid41619x355 probabilities and exact same native logit graph.
Candidate job2904.1/train2849.7s, explicit450.5s refit allowance, successful
222.213s final fit/no fallback; baseline229.434s also below324s. No quality
or speed claim. H6 baseline COMPLETE loss1.2840150620620987,job3183.8/train3159.8s,
valid824x7 predictions, successful73.797s refit. All10 tuner fitness records
invalid,8 proposals,7 explicit expired lines. Correctly preserved original
CatBoost116.7281s metadata matches116.456s CV, but all three folds HIT its
prediction cache: this is not cold tuner-cost evidence. Exact-match/MAX and
final graph/log audit completed; see new report for full hashes.
H6 candidate automatically STARTED13:42:38, actual isolated exec1308920 live;
initial90.6s completed, composition active. Only remaining full run.
Audit helper v3 corrects source-confirmed {:.6g} significant-digit score
formatting (13 tests pass); use stage-root audit_followup_v3.py for H6 final
pair, retain v2 and all old artifacts. No benchmark/source changes or reruns.

At13:56UTC sole H6 candidate remains ACTIVE in original queue1305782,
benchmark1308881/exec1308920. Stage-specific environment, all7runtime entries,
candidate booster/schema full-map hashes and v3 auditor verify. Initial
stack/CatBoost/XGBoost/LGBM CV evaluations are finite and match their control
values; RF CV active. These are not final selection or outer quality. No
COMPLETE/FAILED/predictions/history; no new training, restarts or changes.

At14:12UTC H6 candidate composition is DONE14:08:32.984 (23.497min),
measured39.4s/fold ->3fold154s cap/1314s search,1621.6s tuning allocation,
117.8s reserve. Initial tuner expired14:11:18.598,fitnessinf; wall165.519s
exceeds rounded154s, with whole-job budget still pending. Trial0 is active.
Original queue/benchmark/exec paths and runtime/environment verify. No outer
predictions/history/COMPLETE/FAILED yet; no new jobs or changes.

At14:27UTC the original H6 candidate queue/benchmark/exec remain live with
isolated candidate environment and absent overlay. All7runtime entries,
run-manifest equality, source.commit and v3 auditor hash verify. Six completed
tuner proposals retain bestinf; seventh starts14:27:23.617. No final artifacts
or terminal markers yet. Inner invalid fitness does not establish outer loss
or full-job failure; refit, whole budget and paired audit are still pending.
No new jobs, restarts, code changes or repeated tests.

Final six-direction closure,2026-11-22 14:43UTC: H6 candidate COMPLETE,
original queue finished14:37:03 and all three hosts have no matching workers.
Independent v3 paired audit gives fabert6 loss1.2840150620620987 on both sides,
byte-identical valid824x7 predictions, candidate3232.8/3209.6s job/train versus
control3183.8/3159.8s. Both budgets pass. Exact native CatBoost graph/parameters/
edges match control, returned history, _tuning_result and final log sections.
Candidate final fit succeeds14:36:50.496,72.627s after generation, no fallback.
All10 tuner records are invalid;6 explicit expired lines, no blanket attribution
for the other4. Original metadata118.16191378701478s (MAX over all3 exactgraph
matches) agrees with117.877s CV but all3 folds HIT prediction cache. This is
correct metadata ownership, not cold cost calibration. Initial165.519s wall
exceeds rounded154s cap; complete-job compliance is independently verified.

All6 directions are closed within6 full jobs. H1 count gate saturated; H2/H4
quality gates fail; H3 outer policy worsens11.4476% while both trials choose
native profile0; H5/H6 outer predictions are unchanged. No general defaults
are justified. Cache-aware cost calibration is a future hypothesis, not an
admitted extra run or a proven remedy. H6 schema repair retains correctness
evidence from the reproducing task-level probe. Full hashes, exact provenance,
limits and final chart are in pr1467_followup_20261122.md and its companion HTML.
After final chart preview/render, the sole study continuation task was deleted
with confirmed deleted=true. No remaining study jobs or audits.

2026-11-23: the user authorized a NEW sequential hypothesis campaign after
each result. The completed six-direction study stays closed. H7 prospectively
tests cache-conditioned composition cost versus fresh tuner cost; protocol,
bounded A-B-B-A cells and admission evidence are in pr1467_adaptive_20261123.md.
No new full AMLB run is admitted by this mechanism experiment.
H7 STARTED11:22:11UTC after13 host contracts passed; exclusive Ruthenium suite
PID1320131 runs the fixed five-cell cache/fresh protocol. One new continuation
task handles this new campaign. Frozen hashes and status are in the new report.

H7 COMPLETE11:31:45UTC, independently audited11:40: cached39.9628/39.9243s
versus fresh112.8223/113.5950s, EXACT same7413-row paired probabilities and
native graph, all3root prediction-cache hits confirmed in both cached cells.
Both fresh CVs exceed1.3*MAXcached=51.9516s; gate passes, ratio at least2.823.
This isolates the combined cache regime, not a single cache layer. Absolute
times/losses are not interchangeable with full AMLB's adapter data path.
H8 is prospectively declared: equal600s policies, one common fixed proposal,
fresh calibration charged, final CV reserved. No outer jobs admitted yet;
details and limitations are in pr1467_adaptive_20261123.md.
H8 v1 guard rejected its own timeout parent BEFORE STARTED; retained unchanged.
Corrected v2 passes31 host contracts and STARTED11:53:59UTC, suite1323491,
wrapper1323490, initial worker1323507. Isolated environment and frozen680-file
manifest verify; no modelling changes. Calibration/feasibility results pending.
At11:57:40 H8 control confirmation is active in the original suite. Initial
and sole proposal CVs are invalid, with partial artifacts preserved. Initial
process87.1296s includes termination grace beyond81.9516s external waiting
allowance; proposal exits normally78.2411s. Evaluator58.1634/60.5498s exceeds
rounded51.9516s CV cap; whole600s policy-budget verification is still pending.
No terminal marker or candidate result, no changes/restarts;680 hashes verify.

H8 COMPLETE12:03:49UTC, independently audited12:12: all680 hashes intact;
saved audit exactly reproduced, SHA79c457ea35045e72bda4931b59ef47e1897ad1ebbf7e758394910195bb443bfd.
Control0 valid CVs/0 valid proposals,240.68375s policy. Charged fresh calibration
candidate3 valid CVs/1 valid proposal,349.51583s policy; both<=600s. Calibrated
cap148.8450s, selected colsample_bylevel=.5; confirmed same-split CV1.7133149501
versus1.7143731903 native. Mechanism gate passes; tiny CV gain is not independent
quality. H9 prospectively tests actual adapter preprocessing fidelity with two
no-fit captures, row/target/representation audit,600s cap. No full-job admission.

H9 COMPLETE12:19:15UTC,22.2641s/zero model fits,819 hashes verified. Actual
adapter/Fedot input preprocessing marks85 of800 features categorical; direct
InputData marks all numerical. API32 numerical values are identical to H7;
APIframe differs only by float32 rounding<=2.9648e-8. Full row/label pairing
passes. This motivates H10 two bounded fresh CVs on these two API representations
against frozen H7 probabilities, with fixed native graph/splits and no full jobs.

H10 admitted after7 host tests23.37s; prospective commit48260d21 pushed first.
STARTED12:24:39UTC, original suite1327630/API32worker1327646 live12:24:50,
isolated environment confirmed. Manifest822files SHAbc35880cb302567eb0cde09b426929cb0c49ad2d1c3f42c66c29d15feacaa440.
Two fixed API-data CVs only; paired audit pending. No restarts/full jobs.

H10 COMPLETE12:32:33UTC and independently audited12:40,822 hashes intact.
API32/APIframe CV0.9242401336464137, byte-identical probabilities, EXACT historical
H6native CV; fresh costs206.3413/207.0910s, stage474.5283s withinlimits. Fitted
trees2998/3000/2996,85categorical columns eachfold. AuditSHA3d9fa3f9afe8c748161e12fa0449e18b3efbedd8b83ce5cce354a1b97f978f21.
H7direct1.71437 reflects different API data contract, not current FEDOT quality;
float32 rounding has no prediction effect here. Cold~207s exceeds historical
cache-conditioned152s tuning cap, without a speed/generalquality claim.
H11 prospectively tests ONLY colsample_bylevel=.5 vs native on actualAPI data,
new CVseed104736,>=1%mean gain/no fold>2%worse, two bounded cells. No full jobs.

H11 STARTED12:45:15UTC after15 passing host contracts and prospective push
4c94e496. Suite1329396/nativeworker1329413 active12:45:41; isolated environment
confirmed,824-file manifest00de65835e6e061b362cec2e8cc5f64d1027045874a051732a5fd5a525dad9f6.
Native control and single fixed proposal on NEWsplit pending; no repeat/full job.

H11 COMPLETE12:53:43UTC, independent audit exact/all824hashes valid. Native
CV.9330059458264569 vs subsampling.9317823676310706, gain0.13114% FAILS1%gate;
stage508.7763s, both valid and underlimits. Closeproposal without extension.
AuditSHA821f7156a6d73325f4333a909593965b84533d473f68b31d1b72209cdb7aad85.
Native best trees2995/2990/2999 all near3000 motivates distinct H12: one6000-tree
CatBoost CV, sameAPI/splits/remainingparams, reuse audited nativecontrol without
refit.600sCV/660sprocess/stage700s;>=1%mean gain,foldguard2%,actual>3000activation.
No fulljobs/defaultpromotion; prospective details in adaptive report.

H12 STARTED13:00:03UTC after7host contracts21.98s/prospective push6978b375.
Only one6000-tree candidate; oldH11control artifacts byte-identical, no refit.
Suite1330764/worker1330780 live13:00:31 with exactisolatedenvironment. Manifest
828files SHA2e5334e5c82000aa4076a4d44a2cebda0bec8a91333ad00d74dc0c753773f6e9.
Actual horizon/quality/700s stage budget pending; no new fulljobs or sourcepatch.

H12 COMPLETE13:05:31UTC, all828hashes/independent audit pass.6000 ceiling
activated actual3542/3936/4004trees; CV.9330059458264569 -> .9290785089350727,
0.42094%gain FAILS1%gate. CV298.6741s/process327.6956s/stage328.5945s valid.
AuditSHA0dea3132a0c6072619056197467f76ee787ae00b93f5e43db74c973931a57b64.
Close candidate with no additional ceilings. H13 prospectively addresses a
different reproduced correctness issue: no-eval-set CatBoost alias collision.
Exactly8tiny synthetic cells, classification/regression and true/false evalset,
native/isolatedpatch;240s internal/300s external stage limit. Gate requires exact
true-path parity and corrected false-path all240rows/12trees, callbacks8threads
preserved. No dataset-quality/fulljob admission; full protocol in adaptive report.

H13 COMPLETE13:21:29UTC,8fixed cells pass,1870hashes and independent audit exact.
Baseline no-eval conflicts reproduced in classification/regression; candidate
fitsall240rows/12trees; true-path parameters and predictions exact. Measured
stage1.321s excludes imports; external300s bound separate. AuditSHA81c242b30757743c7117e8e7fb6ff1ebf72994f6bcbd1b2300cb8fbf38e0861a.
H14 prospectively tests ONE actualAPI all-row fixed3000tree CV against frozenH11
control, use_eval_setFalse only graph change, H13patch required.600sCV/660sprocess/
700sstage; explicitPoolrow evidence,>=1%mean quality/no fold>2%worse. No new fulljob.

H14 STARTED13:28:39UTC after prospective push336a2dba and host26pass/1skip;
suite1333707/worker1333723 active13:28:50, isolatedruntime/nooverlay verified.
Manifest1473entries SHAed9508f4bc6d053d8ea2edc1e630d9ebcc993976b749e10ce11e51fab4f99a25.
Actual full3000tree/all4942rowCV quality and process budget pending; no repeat.

H14 COMPLETE13:32:48UTC/all1473hashes/independent audit exact. CV.9330059458264569
->.9032609807535016,3.18808%gain PASS1%gate/allfoldguard;3000trees/all4942rows
eachfold. CV217.8084/process248.2762/stage250.0525s valid. AuditSHA6b7d5c479eacb5644eefd1995de559b8ba6bf727a108f4b4a8280950bba1ab2e.
H15 prospective actualAPI paid calibration/newsplit104741: fixedhistorical152s
cap vsinitial300s thenmin(300,1.3*freshcost), BOTH1100s including all overhead.
One H14proposal, validincumbent selection, finalconfirmation, max6cells,stage2250s.
Requires extra validproposal AND>=1%newsplitgain/foldguard; no full/default admission.

H15 STARTED13:46:35UTC, prospective0d2112f3 pushed first;24hosttests32.46s pass.
Suite1335200/baselineworker1335216 live13:46:54, exactisolatedenv/nooverlay.
Frozen1468manifestSHAa656efee867702127a0060f6ac90ccf1dd4ca454db4de5e35b8529a3ef680e92.
Both paid1100s policies and NEWsplitquality pending; neverrepeat/patchstartedstage.

H15 COMPLETE14:08:46UTC,all1468hashes/independent auditexact. Validproposal0->1,
control587.7590s/candidate743.3454s both<=1100. Fresh202.8135s calibration yields
263.6575s cap; newnativeCV.9393191375716047 -> confirmedallrow.903242901679233,
3.84068%gain/foldguards PASS. AuditSHA89feb1377094cfe544f2abc876fb9035374e3214b852610af7791537a9a411bc.
Controlinitial/proposal2foldinvalid/nominal152soverrun; confirmationexternaltimeout
197.335s with2foldNPZ but0acceptedrecord, notzero work/infiniteouterloss.
H16 prospective no-fit realparent/caller/callee/API dataframe transport audit,
oneTRAINproxy capture/stage300s,fullprotocol in adaptive report. No fulljob yet.

H16 STARTED14:18:17UTC afterprospective2d177716 and7hostpass21.90s. Parent1337923/
child1337940 active14:18:28, realcaller isolatedenv/nooverlay. Manifest1471SHA
1d37a1f4d29158c558b04332fa3fd4c90d8ad49f59c821213d183450e355006e. No model fits;
fullTRAINtransport audit pending. v1integercolumn-name normalization failure
retained; v2string-schema fixture passes, fullfabert gate remains exact.


## H16 COMPLETE: real parent transport preserves the TRAIN contract

COMPLETE2026-11-23 14:18:47UTC, no FAILED; matching processes absent14:23:52.
All1471 frozen hashes verified before a separate read-only benchmark-python audit;
returned JSON exactly matches saved audit excluding stage_seconds. GatePASS:
7413x800,85categorical, dataframe/index/columns/dtypes/labels and API representation
exactly preserved, ZERO model fits. Parent27.834915060s; stage30.016755847s.
AuditSHA984a772039964e4f2d09ec45694bd253e54d10c237a0d7139cdfa036e48fbe21;
childJSONSHAf3e87ec52db60ee6f0203a2a733700992369886b53341a01bbe2499cc5e9e966;
receivedarraysSHA5fbfe6f8c7f05bcf4b53781b6a375923443d0889373e6557bae554c4926e4133.
Real caller/callee serialization and child API tested with TRAIN-only proxy,
encoded-label sklearn proxy and empty test. Not a full OpenML task/target encoder,
not a quality result or full-run admission. All transport artifacts retained.

H17 prospective actual TunerBuilder/SimultaneousTuner paid-calibration integration,
one fixed all-row proposal plus native initial/final CV,1100s wholeworker.
Singleton choices preserve ALL graph parameters; real final selection/history
audited. Full protocol in adaptive report. No composer/default/fulljob admission.

H17 preflight local2pass/7hostskip, host9pass17.68s. Real tiny tuner/CV/Pool/history
integration verified; stronger serialized-history audit passed without refit.
TinyCV requires5s minimum cap due evaluator1s cutoff; fabertcaps unaffected.
v1failed-preflight artifacts preserved. Model/vendor/harness unchanged.

H17 STARTED14:38:44UTC after prospective ebeac99b push. Suite1340915/worker1340931
live14:38:55, isolatedruntime/nooverlay. Frozen1481manifestSHA
4cb63053ac894c82d3c86c6768516ed75a0364a40dbe7443e5d6ad4a44a96a3f.
Real tuner initial/trial/final integration and1100swholebudget pending; never
restart/patch. Full protocol/audit instructions in adaptive report. No fulljob.


## H17 COMPLETE: actual tuner calibration and selection gate PASS

COMPLETE2026-11-23 14:49:24UTC, noFAILED; matching processes absent14:54:00.
ALL1481manifest hashes verified BEFORE separate read-only frameworkpython audit;
returned JSON exactly matches saved audit excluding stage_seconds. AuditSHA
26a6bf83eaa2f754d69370dc9544a1783fc52cdb886eb746bdce2bfa9167a811;
resultSHA29f827a9aee99993dfbb3ac88b55775af1ce4902f0186a7f0703f81f7bf9076b.
Actual TunerBuilder + opt-in SimultaneousTuner, native initialCV.9242401336464137
(EXACThistoricalH10) -> proposal AND final.8980905917033347,2.829301714percent
lower; PASS1percentmean/everyfold2percentguard. Initialfolds.9485798728137981/
.9169527275116044/.9071878006138384; candidate.9279015701868993/.8866737336060454/
.8796964713170595. Native2998/3000/2996trees;allrow3000each,4942Poolrows/85cats.
Initial208.750968277s ->271.376258759s nextcap; proposal189.699924587s,
confirmation187.642691988s. Admission remaining864.684432507s exceeds reserve
642.752517519s. Internalpolicy621.269943037s; entireworker625.285534889s<=1100;
stage639.704438980s includes separate suite audit. No speed claim.
InitialNPZ50ec9f413f2e384393de500d20efad3c3048b18e10e407d47b46d3a2889132d2;
proposal/final byteidentical46e8f1d12bc13280b5e040476dc1b97c826c9049442bed0b09f7893c71f854a1.
Allrows/classes/split42/graphparams/Poolconstructor/noevalnormalization/budgets
verified; real serialized3generation history reloads with exact graph/fitness,
labels/lineage. Realfinalcheck selected all-row. No retries/refits of oldstage.
ExploredTRAIN/split42, not independentdataset/outerquality. H17 still does not
wire this policy into ApiComposer's remaining-budget/refit accounting or change
defaults. New H17 chart previewed/rendered, previous charts not repeated.

H18 prospective correctness-only adapter opt-in/ApiComposer actualwallbudget/
refitreserve integration. ONE90row synthetic12tree controlledselectedgraph,
realFedot.fit/tuning/finalrefit,300sstage. Local9contracts pass; hosttests pending.
No repeatedfabert screen/defaultpromotion/fulljob; fullprotocol in adaptive report.

H18 local9pass/4skip; host13pass16.15s including actual30row API/composer/
tuner/finalrefit. Explicit originalperfoldcap retained plus wholeCV/policybounds.
Only isolatedApiComposer/adapterflagpatch; no local/shared/defaultmodel edits.

H18 STARTED15:07:06UTC, suite1343790/wrapper1343789 live15:07:14 isolated/nooverlay.
Prospective8af328bf pushedfirst;1482manifestSHA
e6d85d89c2c990e54a1ed87eaa7863224d2bacac6df0608aa488384e3975c56f.
Synthetic90row correctness only; stage300s timer excludes earlyimports/verification,
external330s boundsstartup separately. Auditpending; neverrestart/patch.


## H18 COMPLETE: adapter/composer/refit correctness gate PASS

COMPLETE15:07:20UTC, processesabsent15:09:30. All1482hashesverified THEN separate
read-only frameworkpython audit exactly matches savedJSON excludingstage_seconds.
AuditSHAed6968d40f64a1e12213d86167c9c9f543eccb7271e69bb3d49682264d28233a.
Synthetic90rows: nativeCV.6199288021316188, proposal/final.6198188811869084;
less than1percent gain, so realfinalcheck correctly returns native. Final12trees,
Pool72/18rows, thread8, originalnativebestmodel/detectorparams, fullfinalfit verified.
Actualfit1.462757726s; chargedtuning1.141476s; allocation275.327783490s, fullrefit
reserve32.4s/postfit16.2s intact. Initialcap58.442594497s, paidinitialCV.424315579s;
5s nextcap, proposal.256774307s/final.246564104s. Stage13.791123237s EXCLUDESearly
moduleimports/manifestverification; external330s is separate startup bound.
This is correctness evidence on synthetic data with supplied selectedgraph;
not fabert/outerquality. It exercised native finalrefit, not selectedallrow fullfit.
No mainrepeat/sourcechange. H19 tests that remaining concrete integration gap.

H19 prospective integrated actualfabertTRAIN selectedallrow fullrefit, supplied
selectedgraph/noevolution/noouter. RuntimeunchangedH18; one lifecycle1100stuner+
324sreservedrefit within1500swholeworker. ExactH17CVpredictionreferences,actual
7413rowPool/3000trees/constructor/history/budgets gate. No fullAMLB admission.


H19 preflight local2pass/1hostskip; hostALL3pass18.51s, including actual30row
API/composer/real3CV/perfoldNPZ+Poolrecorder/finalrefit and independent audit;
auditor rejects corrupted actualtreecount. All1472 inheritedsource/vendor/harness
files verified unchanged from H18; only2newdiagnostics. H17probability/result/audit
references and originalTRAINframe/NPZ copied after explicit hash checks, no rerun.
DriverSHA8f30cc1a7cb8dc85bbd49e0e6ce8b9f64200fe0456ff5918641a1ca9c5f62579;
testSHA167f3da282dae59fb34c37ae7760d3932583e2d69865a8d368a9c108da627a49.
H18syntheticselection chart previewed/rendered; no prior chart repeated.
No fullfabert fit before prospectiveadmission and no fullAMLB/default promotion.

H19 STARTED15:20:10UTC after prospective9eb98eb4 push; suite1345497,
wrapper1345496/worker1345513 live15:20:18 isolated/nooverlay, no terminalmarker.
1485manifestSHA8403df6ff11fd184218b1129d6b1812d7daed5b3d9a594882c874aa0b8ec8d43;
protocolSHA07da0cd41892532e783e761a6d2bb6fdfde04cb9e390575f8b834510384bb468.
All1472 inherited code entries unchanged; every frozen hash verified beforelaunch.
Tuning1100s/CV300s unchanged, additional fullrefit324s within wholeworker1500s;
stage1540/external1570. Audit pending; no restart/patch/fullAMLB admission.
Full verification instructions in adaptive report, including actual7413rowPool,
H17prediction fidelity and separately charged finalfit/wholeprocess limits.

H19 COMPLETE15:34:49UTC, processesabsent15:39:01. All1485hashesverified then
separate read-only audit exact; auditSHA
4ae4241f1e84fa17e93e008d2580c74a2d5fced65a4c9d371da45ce847c0e30d.
CurrentCV.9242401336464137 ->.8980905917033347, exactH17probabilities/2.8293percent
gain, selectedallrow. Actualfinal3000trees/one7413rowPool/85cats/constructorverified.
Initial205.251390s->266.826807cap; tuning588.913834s/refit238.388304s<=324;
Fedot.fit836.992852s/process865.367661s<=1500/stage878.880485s. GatePASS.
Suppliedgraph/noevolution, TRAINselfloss.9259419664 diagnosticonly; no outer/speedclaim.
H20prospective no-fit historical composition-entry graph/budget replay, fixedH6two
histories/timestampcases, conservativeexternalSTARTED clock, actualApiComposerhook
stoppedbeforeTunerBuilder. No training or fulljob repeated;180s/210sexternalbound.
Protocol/gates in adaptive report; no fullAMLB/default admission.

H20 local5pass2skip/host7pass18.10s no-fit preflight. Factory-only v1 omitted
composer initialization (5pass1fail retained); corrected using real initialization,
unchangedpolicy. All1474 inheritedcode hashes checked; mainreplay prospective.

H20 STARTED15:49:44.836272UTC, suite1348296/wrapper1348295 live15:49:55 isolated,
nooverlay/no terminalmarkers. Prospective87396dbd pushedfirst. Frozen1489manifestSHA
d5f4f6eb2c41e20b48b5b844cdf438e2bc1de7839eae32d5715d8edc946ef3f3;
protocolSHAa52101f633c3dcf0aefd66ea3d0165d1d3d31220f31ba79028e29240f73a7030.
No-fit historicalentry audit pending;180s/210s external, no retries/startedpatches.

H20 COMPLETE15:49:59UTC/all1489hashes/separatereadonlyauditexact; originalsource
timing evidencehashes checked, processesabsent15:54:02. AuditSHA
7f79830eea6436a8200175011320f56853ad94e9c6cc0450eecb1c6696b61236.
Bothhistoricalgraphs enterpaidpolicy/0fits. Remaininglowerbounds1730.052/1684.925s,
allocation1100s; H19tail+postfit989.302138s fits. Stage14.518648s; nofuturetimeclaim.
H21explicitprospectivefullpair admitted in adaptive report: NEWfabertfold7,
seed104735both, actualevolution/fullAMLB, originaltuner vsunchangedpaidpolicy,
sameH13/H18runtime/observer. Baseline thencandidate automatically,1h8c/3600sjob,
API3240/refit324/tunercap1100/CVcap300;external3900+5each/7950+5queue. No retries.
Mechanism and descriptiveouter1percentgates separate; noouteradaptivechoices.
Fold7labels overlap previouslyexploredTRAIN, not untoucheddata. Local5pass4skip;
host6framework+2realtransport+1readonlyaudit contracts pass; v1failuresretained.
No mainfold7fit before prospectivepush/hash. No default/generalpromotion.

H21 final1476inheritedcode check passes exceptdeclaredcommon observerfactory hook;
adapterSHAcb5d81e78759afec394f74e9427aa1c06d05b1319eea622e938a2677d6a7733c.
Model/vendor/H18policyunchanged. Four diagnosticmodules/hashes in adaptive report.

H21 fullpairSTARTED16:11:17UTC after097a3a37prospectivepush; baseline16:11:18,
queue1351618/wrapper1351617/benchmark1351619/actualexec1351664 live16:11:33isolated,
nooverlay. Candidate alreadyqueued/notSTARTED; no duplicate/restart/patch.
1496manifestSHA2811371bc5db136402aa89a1e2bd5d076eba4553e5684e50bed308085ffd60c1;
protocolSHA220c855499e0c0817bc4b9bb97a9def16e04f9dbd82864321e85006e27250c04.
Fulloutcomes pending; readonlypairaudit onlyafterbothterminal, before anyouterclaim.

H21 queue finished16:12:02UTC, BOTH FAILED before Fedot.fit: custom run/cache
directory absent, BaseCacheDB Path.samefile raises FileNotFoundError in constructor.
Processes24.067041/16.599972s, exitcode0 does not mean valid benchmark. All1496hashes
verified; originalsuccess-pathauditor fails on absent fit.json. Separate readonly
failure audit SHA c3393e056c266e8c525600e9a3b09bb7778bc5d49aa7dcce56430c5715198758.
Zero training inferred from traceback+sourcecontrolflow; no fitcounter installed.
No validouterresult/infinite-loss substitution, no fulljob retry/stagepatch.
H22prospective distinct constructor/cache preparation contract:4fixed nofit cells,
missing/preparedcache x policyfalse/true, actualadapterfactory/caches enabled.
Newexclusive directory helper tested local6/host6pass; all1480 inheritedcode unchanged.
Each60s/stage270s/external300+5,8threads/sequential/no datasets. Full protocol in
adaptive report; no model/default/sharedchanges or automaticfullpair admission.

H22 COMPLETE16:22:07UTC, all1487hashes/separatereadonlyauditexact; processesabsent.
AuditSHA35864d46a31a1a69d2b4c058784276eff3289dcd7094bf1885cc77b0d1521b9d.
Four constructor cells PASS: missingcache reproduces failure; preparedcache builds
3emptyisolatedSQLitecaches bothflags; allfit/evalcounters0,stage44.660257s.
H21 remains FAILED, no fullpair retry. H23prospective distinct synthetic real
parent/callee/adapter.run/liveevolution/tuning-or-fallback/refit/prediction lifecycle,
90TRAIN+30syntheticTEST/6cols/3classes,seed104753data/104735model. Bothflags sequential,
nativebest_quality operations/params, bounded1generation/pop4, NO suppliedgraph.
API216/perfit21.6s, parent330/stage670/external700+5; no qualitygate/fabert/fullretry.
All1482 inheritedcodeunchanged; local7/host7 preflightpassed, mainfit not yetrun.
Full controls/gates/scope limitations in adaptive report. No shared/defaultchanges.

H23 STARTED2026-11-23T16:28:27UTC after prospective5e90fbfa push.
Suite1355125/wrapper1355124/benchmarkparent1355133/frameworkchild1355152 live16:28:45;
parent exactstage/vendor:source:harness, realchild prepends stage/harness; nooverlay.
First prepared-false syntheticcell active, second alreadyqueued sequentially.
Never restart/duplicate/patch STARTED stage. All1482 inheritedruntime hashes unchanged.
Frozen1489manifestSHA3ccad8b335de46cf05472ae5a0e08ece95683c94d79f0c1483e44b352e781f34;
protocolSHA98d37245147845befcae14dcb574658d51c8856ae1bb1efab51157d5d5fb25e3;
driverSHAddf4ff35adc574053f779cc51e328a01ea8192c86e0eff457a9ba9f7fd5549aa;
testSHAec9d381a80e0eaa408faeedfd4a79b6641b1a1ec00da08184a144cd994f649a0.
After terminal FIRSTverify1489 hashes, then separate readonly frameworkpython
live_adapter_contract.py audit --stage STAGE with isolatedPYTHONPATH/AMLB_PATH.
Compare savedindependent-audit excludingstage_seconds; inspect actualprocessabsence,
history/graphs/policybranches, syntheticpredictionserialization and partialCVs.
FAILED requires exactcause/newreadonlyauditor only if necessary, no rerun/patch.

H23 COMPLETE16:34:10UTC, all1489hashes then separate readonlyauditexact, processesabsent.
AuditSHAab5d1e9a0b2b1d81ad63ff4f2b9ec39810f942da701bd16d5e4488931eaf4c16;
stage342.281218s, process161.957711/158.581224s; syntheticlifecyclecorrectnessPASS.
Both realcomposition graphs identical5node logit/knn/scaling/xgboost/lgbm; candidate
ineligible_original_path, ALLROW neverused. Originaltuner54/55validtrials; original
0.05percent finalselection/fitness/lineage separatelyverified, auditSHA
0c5a3d6732add4ef91ef1b971fc1d0f214d36f16304f4f37920f8a34a73dff6f.
No policyquality/speedclaim. Same seed does not control Hyperopt default_rng entropy;
both actualfmincalls omit rstate. Historicaluniquecause NOTestablished.
H24prospective distinct nofit fourcell common/differententropy x policyfalse/true,
actualcomposer/originalHyperopt with deterministicgraphscalar objective,4trials,
zero model fits. Within-stream exacttrial/history/selection parity; across-stream
proposalchange, hooklegacyRNGstatedigests unchanged. Local2pass1skip/host3pass16.19s.
All1484runtimefiles unchanged;60sworker/270stage/300external+5. Fullprotocol in
adaptive report. No H21retry or shared/default/RNGpromotion.

H24 STARTED16:47:35UTC20261123 after prospective3c4ca921 push. Suite1363934/
wrapper1363933/worker1363942 live16:47:49 exactstage/vendor:source:harness/nooverlay;
terminalmarkersabsent. Neverrestart/duplicate/patchSTARTEDstage.
Frozen1492manifestSHA28b18c87f39559f949ac7cb160c215be6dfc512dabc9370e71764810e283e873;
protocolSHA3bba31962d2639bcbc4225ca8a96ef131b21fcf6a57d0c35166640cd5bbfd5a9;
driverSHA806d2104d83049505d566ec00a957978bde7fcd9507cc5b62c55289ec7437e81;
testSHAbe285cc16ec75af51f8876a3027ecf03592b8891c2cc84dd88e49beccad0c3e1.
AfterCOMPLETE FIRSTverify1492hashes, then readonlyframeworkpython
fallback_rng_contract.py audit --stage STAGE with isolatedPYTHONPATH/AMLB_PATH.
Compare savedindependent-audit excludingstage_seconds; inspectactualprocessabsence,
sixanalyticalcalls/twoentropyrequests/twofmincalls,flagparity/hookRNGdigest/serialized
historylineage/zero fits. FAILED investigateexactcause withoutrefit/retry/startedpatch.

H24 COMPLETE16:48:33UTC/all1492hashes/separatereadonlyauditexact/processesabsent.
Audit272eaa77cfa6473a1d1d806b2ed9f68a2184725fc9ba8349b9ba3e2f6c26924b;
stage58.525517s, four6-call analyticcasesPASS/0fits. Sameentropy flags exact,
differententropy proposalchange;ineligiblehooklegacyRNGstateunchanged.
H25prospective distinct explicitrandom_state opt-in in NEWisolatedGOLEMvendor,
sameGenerator passed to BOTHfminpaths;defaultNone compatibility with frozenH24.
ActualTunerBuilder/Hyperopt/selection/history,4fixedno-fitcases, same/differentseed
anddefaultcontrol;analyticobjective only. No API/adapterseedwiring/defaultpromotion.
All1486codeverifiedbeforetwo declaredvendorchanges;model/FEDOT/H18unchanged.
Local1pass2skip/hostv2 3pass14.42s;v1 2pass1fail14.34s retained (diagnosticcounted
internalTPEseededgenerators;observercorrected,patchunchanged). Worker60/stage270/
external300+5,no retries/fullpair. Exactcontrols/hashes/gates in adaptive report.

H25 STARTED17:01:42UTC20261123 after prospective92a74a12 push. Suite1365424/
wrapper1365423/worker1365452 live17:02:02 exactstage/vendor:source:harness/nooverlay;
terminalmarkersabsent. Neverrestart/duplicate/patchSTARTEDstage.
Frozen1502manifestSHA6bbeb32b85a3f461c6d770f66c6637478a9cc9aa1f04809417495bd23fec4ec2;
protocolSHAc1b82bf818b21fc5adcf884d0ee754ca4cef57bb74061c8afac72b907f534b87;
driverSHA72610979871baeea6562a503e0a0a3e63da9c48746b8f4aa7389b0e58b8f9398;
testSHAb50f7bbe67523039ea92dc0ea127f821f861e2ca7c6d35d27e3b7f0c6de04bf3;
vendorpatchSHA6e963c1364753abdf268b754949054a05ba12d0eeb6c3ba86a76eb6fef5486b1.
All1486inheritedentries checked with onlytwo declaredvendor changes. Beforelaunch
everyfrozenhash verified. AfterCOMPLETE FIRSTverify1502hashes THEN separate
readonlyframeworkpython seeded_tuner_contract.py audit --stage STAGE underisolated
PYTHONPATH/AMLB_PATH; compare savedJSONexcludingstage_seconds. Checkprocessabsence,
samegeneratoridentity/continuousstate,seededno-unseededrequests,6analyticcalls,
historylineage/final.05percentselection/defaultH24parity/zerofits/budgets.
FAILED requires exactmechanismanalysis; no retries/sourcepatch/refit.

H25 COMPLETE17:02:41UTC/all1502hashes/separateauditexact/processesabsent.
Audit9765ec3234c8f58efbd3174942c695835244b396a8b226a1ac5920619f80febd;
stage58.982354s,4analyticcasesPASS/0fits. SameSeedexact/differentSeedchangestrials,
sameadvancingGeneratorbothfminpaths,defaultEXACTH24. No APIseedwiring/qualityclaim.
H26prospective distinct adapter _tuner_random_state validation and ApiComposer
original/paidbuilder routing,4NOFITcases absent/null vs explicitstring/integerseed.
Newisolatedadapter/ApiComposer/paidpolicychangesONLY,H25vendor/modelunchanged.
Originalcalls/history mustmatchfrozenH25;paidfake1.0/.9 exercisesreal1percentselection
with exactnative3000/allrowproposal and budgetbounds. No actualparenttransport/
Fedot.fit ormodelquality. Local14pass2skip/host16pass15.17s;mainnotrunbeforeadmission.
Worker60/stage270/external300+5, no retries/default/fullpair. Details in adaptive report.

H26 STARTED17:18:38UTC20261123 after prospective9589b7a3 push. Suite1366857/
wrapper1366856/worker1366865 live17:18:48 exactstage/vendor:source:harness/nooverlay;
terminalmarkersabsent. Neverrestart/duplicate/patchSTARTEDstage.
Frozen1503manifestSHAebb750383337a83c519be3e697c1bc4c1019e8615eed69b54eff9a8637956f66;
protocolSHA6ac2875348d1f330a0834c3954f61a8b610f90e45cd4fc8f515e359b82d11d9c;
driverSHA0ff664103937af97a408427bfb1ee74e97ea8194b980d723676182f08c3abe8f;
testSHA4b9e589fae4f88754ca4635780de4a54b2aa8ba9baa17ef183fb08c66e5b5f95;
composer-seed.patchSHA0bf4bbee548aa2692ddba96bd19fc85550dba46ee57f3e50fa34bbccc346f730.
All1489inheritedentries checked against exactlythree declarednewruntimechanges;
every1503frozenhash checkedagain beforelaunch. H25vendor/H13model unchanged.
AfterCOMPLETE FIRSTverify1503hashes THEN separate readonlyframeworkpython
composer_seed_contract.py audit --stage STAGE with isolatedPYTHONPATH/AMLB_PATH.
Compare savedJSONexcludingstage_seconds; verifyactualprocessabsence/originalH25
analyticparity/paidfixedproposal andhistorylineage/seedrouting/caps/0fits/budgets.
Failedrequires exactmechanismanalysis, no retries/sourcepatch/refit. No qualityclaim.

## H26 COMPLETE/audited; H27 prospective real seed transport

H26 COMPLETE17:19:39UTC20261123, all1503hashes verified FIRST; separate readonly
frameworkpython auditor EXACT savedJSON excludingstage_seconds; processesabsent
17:24:09UTC. AuditSHA97cddc3a294b33ffe425d00c1206370466148fa3eeb3538c3eba5d7b65d65e9b.
Stage61.357365873s; process16.147264/11.850353/10.287270/10.537957s.
AllfourcasesPASS/0fits: originalsixanalyticcalls/historyEXACTH25, paid3calls/
1proposal/native1.0->allrow.9 artificialscalar/real1percentselection; explicitseed
reachesbothbuilders, defaultbehavior preserved. Cap300->5/refit324/postfit162/
allocation<=1100/admission>=110 verified. First stdoutJSON extraction encountered
importlogprefix; parser corrected outsidefrozenstage, readonlyauditrepeatedwithout
anyfit/write. Auditoritselfpassed bothcalls. No modelquality/timedreproducibilityclaim.

H27 DISTINCT realparent/caller/callee transport integration, new
seed-transport-contract-20261123. H26 testedfactorydirectly, not serialization.
ALL1492 inheritedsource/vendor/harnessentries unchanged, H26runtime/H25vendor/
H13model retained; only seed_transport_contract.py/test_seed_transport_contract.py
added as root+source diagnosticcopies. Shared/default/localcore untouched.
Fourfixedcases original-none/original-seeded/paid-none/paid-seeded; absent/null/
string104758/integer104758 respectively; modelseed104735 separate. Actual
framework.run_fedot_tabular -> caller.run_in_venv -> callee.call_run -> received
config -> unchangedadapterfactory -> actualcomposer/TunerBuilder/Hyperopt/history.
Entrypoint/interpreter/rconfig substitution and TemporaryDirectory retention only.
H26generatedexpectedconfig checked then replaced by actualreceivedconfig atfactory;
actualtypedparent/child/factory values recorded. No adapter.run/evolution/Fedot.fit.
Empty syntheticTRAIN/TEST arrays; no realdataset/labels. Manualfitclock/18row
structuralbuilderinputunusedbyobjective. Fedot.fit/Pipeline.fit forbidden.

H23graphONLY and four H26 analyticreferences hashguarded:
original-none d7ed2d88aedfccfa65aff649c874387cb40e54f0c920023795c186e356cc5fc6;
original-seeded f714ced8672926675ef206f60d402a633f17b3d329036a57150dad50fa13c67b;
paid-none 1e8248bffe2da1ec68e0009f8ec5a3ee5454ba08391e7958e15f3370a7ff6f1e;
paid-seeded cd5736efaea678f3287158688d402858c8d517bf68fb8610b4ca0f70a801096f.
No borrowedmodelquality. GateEXACTtypedconfig/actualcomposerseed; onefactory;
differentparent/childPID andreturnedchildartifactSHA. Original6calls/2fmin andpaid
3calls/1fmin matchH26graphs/scalars/returnedgraph/builders/history/requests. Reload
serializedhistory/recomputeanalyticvalues; paidONEuse_eval_setFalse/native3000/
real1percentselection/caps300->5/refit324/postfit162/allocation<=1100/admission110.
Seeded0unseededrequests/default2or1; zero fits. ParentexactPYTHONPATH, childexpected
harnessprepend; nooverlay. No modelquality/speed/fullretry/defaultpromotion.

Childinterrupt60/measured60,parentcall80/wholeparent90+max5killgrace(over90fails),
stage390/external420+5;4sequentialcells/8threads/noretries. Additionalparentallowance
is benchmarkimports/serialization/startup/cleanupONLY; H26tuner/APIcapsunchanged.
Local7pass2hostskip;hostALL9pass35.36s, actualseededtransport bothroutes onDIFFERENT
tinylogit/scaling and CatBoost12tree NOFITsmoke; retainpreflight/contracts-v1.log/
pytest-v1. MainH23/native3000transportcases NOT runbeforeprospectivepush/hash.
AfterCOMPLETE verifyfrozenmanifestFIRST, then separate readonlyframeworkpython
seed_transport_contract.py audit --stage STAGE underisolatedPYTHONPATH/AMLB_PATH,
comparesavedJSONexcludingstage_seconds andverifyprocessabsence. Partialnotcomplete;
FAILED exactmechanismanalysis/noautorepeat/noSTARTEDsourcepatch.

H27 STARTED17:31:12UTC20261123 after prospectiveb624c71f push. Suite1368575/
wrapper1368574/benchmarkparent1368583/actualframeworkchild1368601 live17:31:26.
Parentexactstage/vendor:source:harness;actualchildexpectedharnessprepend/nooverlay;
terminalmarkersabsent. Neverrestart/duplicate/patchSTARTEDstage.
Frozen1504manifestSHA9d46f0bfd537ae090731b1bf4b7c488187abceda115f0ff5d8eeebcf2f499def;
protocolSHAeaa11c3b2189e902184f57f8f0696436c7530906f5b90620ff54618533c9e15f;
driverSHA99341dea0305156c1747a6ddb72c0d7d8cbad2635e97d34d7f723d936c967d1e;
testSHA99d1e1833cdfb776e044adb6ef82c74bed82ae0725472900a8461132f9d6d199.
All1492inheritedcodeentriesUNCHANGED, all1504manifestfilesverifiedbeforelaunch.
AfterCOMPLETE FIRSTverify1504hashes THEN separate readonlyframeworkpython
seed_transport_contract.py audit --stage STAGE isolatedPYTHONPATH/AMLB_PATH;
compareJSONexcludingstage_seconds (stdoutmayhaveimportlogprefix),processabsence,
actualtypedconfig/original+paidanalyticparity/H26reference/history/0fits/budgets.
No retries/STARTEDsourcepatch/refit/defaultpromotion or fullpairadmission.

## H27 COMPLETE/audited; H28 prospective real fixed-count seeded fits

H27 COMPLETE17:32:33UTC20261123, all1504hashes verified FIRST; separate readonly
frameworkpython auditor EXACT savedJSON excludingstage_seconds; processesabsent
17:39:14UTC. AuditSHAfbac427a0c8754c44ae4cc714e2b4ac95a8269e612c49cd0e38e56e2b19e296b.
Stage81.031838318s; wholeparent21.164574/12.997588/13.048430/17.502939s;
childinstrumented1.509309/.921296/.822483/.986415s (notwholechild/importtime).
AllfourcasesPASS/0fits. Actualparent/caller/callee preserved absent/null/string/int
seedvalues through factory/composer, original/paid downstreamanalyticresults EXACT
H26, serializedhistory/lineage and budgets independentlychecked. No modeltraining,
qualitygain or timed-searchreproducibilityclaim. H27sources/results frozen.

H28 DISTINCT replacing artificialobjective with real model CV and actualFedot.fit,
new seeded-fit-contract-20261123. H25-H27 established seedcapability/routing/transport
but used graphSHA/artificialscalars; reproducibilitywithrealtraining remaineduntested.
Twofreshprocesses first/second with SAMEexplicitseed104760/modelseed104735 and fixed
fouroriginaltunertrials. Supplied logit(C1)<-scaling graph via initialassumption/
compositionsubstitutions; actualadapterfactory/Fedot.fit/composer/originalfallback/
TunerBuilder/Hyperopt/3foldCV/finalselection/fullTRAINrefit/TRAINprediction. Paidflag
true butgraphineligible: expectedoriginalfallback, noallrowproposal. No evolution,
parent/callee orfulladapter.run; no objective/entropy substitution. Fmin/fit/builder
observation and existingH21 CVobserver only. Cachesdisabled. ALL1494inheritedcode
unchanged; onlyseeded_fit_contract.py/test_seeded_fit_contract.py root+sourcecopies.
Shared/deployed/default/localmodel untouched.

Fixed synthetic90TRAINx6 numeric/3classes. RandomState104761 normalfeatures,
y=arange90%3,x0+=.8*y,x1+=.5*(y==1). No realdataset/outer/testlabels, nohistorical
fitness/reference reuse. Main90rowdata NOT evaluatedbeforeprospectivepush/hash.
Two repeats are the prospective freshprocessreproducibility comparison, not an old
screen/fulljob retry. Noqualitygain requirement/search/boostingceilingchange.
Gate6validrealCVevaluations each (initial+4proposals+confirmation),18foldNPZ each.
Independentlogloss/probs/classes/rows/split42 and serializedhistoryreload/lineage;
EXACTtrialgraphs/fitness/finalselection(.05percent ORIGINALthreshold)/returnedgraph,
normalizedhistory and all18CV+1finalTRAINprobarrays acrossprocesses. Confirmonebuilder
seed104760/twofminSAMEadvancingGenerator/statecontinuity/exactstatesacrossprocesses.
Atleast19observedPipeline.fitcalls each (18CV+fullrefit), notzero fits. FinalTRAIN
prediction is reproducibilitydiagnosticONLY, notgeneralization/selectionevidence.

API54s/perfit5.4s/wholeworker90+max5killgrace(over90fails),stage210/external240+5;
2sequential8threadworkers,noretries/extensions. Bounds smaller than earliercontracts;
fixed4trials mustfinish withinexistingbudget, not extendtimedsearch. Negative gate
closesmechanismwithoutautomaticrepeat. Local1pass1hostskip;hostALL2pass18.48s,
actualrealfit on DIFFERENT30rowdataset/seed104762, sixCV/history/finalrefit audit and
intentionalNPZprobabilitycorruption rejectedwithoutrefit. Retainpreflight/contracts-v1.log,
pytest-v1/original+damagedcopies. No failedpreflightversions.
AfterCOMPLETE verifyfrozenmanifestFIRST then separate readonlyframeworkpython
seeded_fit_contract.py audit --stage STAGE withisolatedPYTHONPATH/AMLB_PATH;
comparesavedJSONexcludingstage_seconds,verifyprocessabsence/CVprobabilities/history/
RNG/finalrefit/budgets. Partialnotcomplete; noSTARTEDpatch/refit/autoretry. NoH21retry,
fullpair/defaultpromotion/arbitrarygraph or timed-searchreproducibilityclaim.

H28 STARTED17:45:18UTC20261123 after prospective7d387047 push. Suite1370039/
wrapper1370038/worker1370047 live17:45:28 exactstage/vendor:source:harness/nooverlay;
terminalmarkersabsent. Neverrestart/duplicate/patchSTARTEDstage.
Frozen1501manifestSHA734e896aa8f93cf58cd53624c883e8918de984b0e25c4824d068934326b09e84;
protocolSHAad94c047c0209f0aca16ef6ba0f1f54b06a381b03b58e93475aaa587063475e4;
driverSHA647e1a2c006b86c9f3c4455dfee2ba7206b0c7acdb58ebff0b0e4189c7414245;
testSHA8533241926376527a6d79f50fdd6bbdf5062f8a5275507cf918e279e55071a1e.
All1494inheritedcodeentriesUNCHANGED/all1501manifestfilesverifiedbeforelaunch.
Hostpreflight recorded19actualPipeline.fit calls/APIfit2.029586s, bothfminSAMErng;
main90rowcomparison stillpending. AfterCOMPLETE FIRSTverify1501manifest THENseparate
readonlyframeworkpython seeded_fit_contract.py audit --stage STAGE isolatedPYTHONPATH/
AMLB_PATH,compareJSONexcludingstage_seconds/actualprocessabsence/history/CVprobarrays/
seedstate/selection/finalrefit/budgets. Noqualitygain/default/fullpairadmission.

## H28 COMPLETE/audited; H29 prospective seeded live-composition neutrality

H28 COMPLETE17:46:02UTC20261123, all1501hashes FIRST then separate readonly
frameworkpython auditor EXACT savedJSON excludingstage_seconds; processesabsent
17:54:15UTC. AuditSHA46be99bd2c91b6ba4bfb9327208eb29bfca973b353767c1f1f3b048aeacfca80.
Stage43.516498758s/process16.952689+12.492523s; actualFedot.fit1.952463+1.959250s.
Both19actualPipeline.fit/6validCV; all18fold+1finalTRAINprobability arrays EXACT,
as were graphs/fitness/historylabels+lineage/finalselection/RNGcontinuousstates.
Initial/confirmation1.0770961024122785 equal; ORIGINAL.05percentthreshold correctly
returnsnative. ReproducibilityPASS, notqualitygain/paidallrow/liveevolution result.
Suppliedlogit/scaling/fixed4trials only; no timed-search/arbitrarygraphclaim.

H29 DISTINCT differential ineligible-policy behavior AFTER real livecomposition,
new live-seed-contract-20261123. H23 showeddifferentoriginalHyperopttrials with
uncontrolledentropy/timedstopping; H24-H27 analyticcontracts and H28 realfits used
suppliedgraphs. New commonexplicitseed+fixed4trial diagnostic controls permit actual
livepipelinecomparison without attributing H23 uniquely to entropy. Two cells
prepared-false thenprepared-true; onlypaidflag differs. BOTH tuner104760/model104735.
Actualparent/caller/callee/adapter.run/Fedot.fit/GPComposer/liveevolution/tuning/refit/
prediction. H23lifecycle functions reused with diagnosticentrypointredirect and new
syntheticgenerator/settings/observationalbuilder+fmintrace. No actualcaller/callee/
adapter/source/vendor/model edits; ALL1496inheritedentriesUNCHANGED. Onlynew
live_seed_contract.py/test_live_seed_contract.py root+sourcecopies.

Newfixedsynthetic90TRAIN+30syntheticTEST/6cols/3classes RandomState104763, x0+=2*y,
x1+=y==1,last2categoricalcols fromarange240%4; sameH23shape/schema,NEWdata. No real
outerlabels/fabert/OpenML/historicalfitness. Bothnativebest_quality/sequential8threads,
num_generations1/pop4/portfoliofalse/finalremainingrefitfalse; NO suppliedgraph/
initialassumption/compositionsubstitution/topologyrestriction/newboostingceilings.
Ordinarycompositioncaches enabled with separatefreshpreparedrun/cache;no tunercache.
Configuredpop4 is not an asserted observedgenerationsize. Actualgenerationcountsrecorded.
Fixed4originaltuneriterations applied in diagnosticcontext; no entropyinterception.

Separate lifecycle gate: actualonecomposition/historyfinal_choices/finalgraph,
valid30x3probs/syntheticlabels/argmax/caches, independentlyrecomputedCV including
partialNPZ/resource/refit/wholeprocess. Mechanism APPLICABLE ONLY when actualentry
compositiongraphs MATCH, candidateineligible_original_path, BOTHsixvalidCV (initial+
4proposals+confirmation). Differentgraph/eligiblepaidpolicy/partialcount -> negative/
inapplicable, neverforcegraph/retry/addfold. Applicablegate EXACTtuninggraphs/fitness/
normalizedtuninglabels+initialparentlineage/ORIGINAL.05percentselection/returnedgraph,
all18CVNPZ andsyntheticpredictionarrays; actualseededbuilder/commonadvancingGenerator/
twofmincontinuousstates/exactstatesacrossflags. LifecyclePASS distinctmechanism_passed.
Syntheticpredictions serve correctness/equality ONLY, no qualitygain gate oroutersearch.

SAMEH23liveevolutionenvelope maxruntime240/API216/perfit21.6/childinterrupt300,
parentcall320/wholeparent330+max5killgrace(over330fails),stage670/external700+5.
Not a blindH28capincrease: newmechanism includesrealcomposition/parenttransport;
originalAPIresourcepolicy unchanged/proposalcount bounded4.2sequential8threadcells,
noretries/extensions/fullpair/defaultadmission. MainnewdatafitNOT runbeforepush/hash.
Localv1 4pass1fail1skip: Windowsliteralpath mismatch in testfixture, archived
preflight/local-test-v1.py/local-preflight.json; correctedportablePathstring only,
runtimeunchanged. Localv2 5pass1skip;hostALL6pass17.68s realcomposer/Hyperopt
observationalforwarding on DIFFERENTtinylogit NOFITanalytic smoke, redirectargument
preservation and negative/inapplicability cases. Retaincontracts-v1.log/pytest-v1.
AfterCOMPLETE verifyfrozenmanifestFIRST then separate readonlyframeworkpython
live_seed_contract.py audit --stage STAGE isolatedPYTHONPATH/AMLB_PATH; comparesaved
JSONexcludingstage_seconds/processabsence/actualhistories/graphs/RNG/CVprobs/resources.
Failed exactmechanismanalysis, noautorepeat/STARTEDpatch/refit. NoH21retry orclaim
of arbitrarygraph/timed-search reproducibility/paidallrowquality/speed/defaultpromotion.

H29 STARTED18:01:32UTC20261123 after prospectiveea5f2722 push. Suite1371464/
wrapper1371463/benchmarkparent1371472/frameworkchild1371490 live18:01:43.
Parentexactstage/vendor:source:harness;childexpectedharnessprepend/nooverlay;
terminalmarkersabsent, secondcellalreadyqueued. Neverrestart/duplicate/patchSTARTEDstage.
Frozen1505manifestSHA5e19e6c516caf313319f577ec328129fd0caf381ec2bc5601d810d6ce1725a45;
protocolSHA32d7af25efdf8a5f6268ab0af96e5da3fc5fcd3a5ab87e31a83fe556e2e50c92;
driverSHA91015a694e2fb219c93ad7542e8ae8cc5a29252cc7dcc44cdef3ae67aaaf620e;
testSHA52fda9e1bd3e808336ef977c54afdd419543acfad90bf957f6710fe7f7773bf3.
All1496inheritedcodeUNCHANGED/all1505filesverifiedbeforelaunch. AfterCOMPLETE
FIRSTverify1505manifest THEN separate readonlyframeworkpython live_seed_contract.py
audit --stage STAGE isolatedPYTHONPATH/AMLB_PATH; compareJSONexcludingstage_seconds
andactualprocessabsence. LifecyclePASS andconditionalmechanismgate MUSTreported
separately; negative/inapplicable noforcegraph/retry/extraqualitysearch/defaultpromotion.

## H29 COMPLETE/audited; adaptive continuation stopped

H29 COMPLETE18:04:24UTC20261123. FIRST all1505manifesthashes verified; separate
readonlyframeworkpython live_seed_contract.py audit EXACT savedJSON excluding
stage_seconds; actualprocessesabsent18:09:14UTC. FrozenauditSHA
5db48cb699ee236335e9a6c970f58532f34c2a7ffdeca752910724decf0043a9.
Stage172.727467616s; process75.483345+78.445979s, actualAPI49.195220+50.577452s,
composition42.003388+43.266552s, finalrefit.214319+.205044s. AllprospectivebudgetsPASS.
Bothactualcompositiongraphs lgbm<-scaling with EXACTsameparameters; initial4,
extended5, observedgeneration8, finalchoice1 onbothsides. No suppliedgraph.
Candidatepaidpolicyineligible_original_path; ALLROWNOTUSED. SixvalidCV/4validtrials
each; all18CVNPZarrays and syntheticpredictionarrays EXACT acrossflags. Serialized
tuninggraphs/fitness/labels/initialparentlineage/returnedgraph andbothfmin continuous
seed104760 RNGstates EXACT. LifecyclePASS, applicabilityPASS, H29mechanismPASS.
This is conditionalineligiblehookneutrality on this fixed-count syntheticlivecase,
not paidallrowquality, uniqueH23historicalcausality, timed-search/arbitrarygraph
reproducibility, speed, outergeneralization or defaultpromotion.

InitialCV.4786680228945414; besttrial/confirmation.6535260037502248 onbothsides.
ORIGINAL.05percentselection correctlyreturnednative. Nested inheritedH21auditor
proper_selection/mechanism_passed=false refer its ALLROWgate only; the H29outer
mechanism_passed=true and independentfallback_history checks verifyoriginalselection.
Threeuniformloss1.09861228866811 proposals are valid evaluatedmodels, nottimeouts,
missingfolds or infiniteouterloss. No adaptivechoice uses syntheticTESTloss.

Read-only follow-up of the firsttrial's parameter coverage used actualfrozen
PipelineSearchSpace/PipelineAdapter/get_node_parameters_for_hyperopt, ZEROmodel fits.
Of12LGBMsearchparameters, only3areexplicit in nativegraph and fixedininitialsearch:
bagging_fraction,early_stopping_rounds,extra_trees. Other9(class_weight,
colsample_bytree,force_col_wise,learning_rate,min_data_in_leaf,num_leaves,reg_alpha,
reg_lambda,subsample) are sampled. All9explicitnativegraphparameters remainunchanged
infirsttrial, while the additional9searchvalues are inserted. Thus search-near-initial
is NOT an exactnative/defaults rerun; this is existingdocumentedpartialinitialization,
not evidence of a lostincumbent or seed/flag regression. Nativeinitial was evaluated
and returned correctly. No claim that any single sampledparameter causeduniformloss.
No source/default/searchspace/modelchange or furthermodelrun resultedfromthis check.

Stop decision: no new DISTINCT mechanism justified by the current auditedexecution
orTRAIN evidence within the authorized constraints. The cache-startup/transport/
composer/seed-routing/real-fit/live-ineligible-path gaps pursued afterH21 are now
covered by H22-H29. This does not establish the untested fullAMLB paid-policyquality
claim. Anotherseed/dataset/graph merely expands these completedscreens; another
fabertfold/fullpair would reopen unadmitted work; changingsearchspace based on this
syntheticsample lacks newtransfer evidence. No H30 ornewfulljob/defaultpromotion
is admitted. H11/H12 and original sixdirectionstudy remainclosed; H21 remainsFAILED.
Futurework requires a new supportedmechanism/scope, not an automaticrepeat.

Peruserstopcondition, deleted ONLY existing continuation task
scheduled-task:command:mcp:2d2515f3-2ee3-40fd-bfd8-44dfdaeb3adc:schedule-task:fedot-adaptive-hypotheses-20261123-v1;
toolconfirmed deleted=true. No replacementtask, subagent orworker launched. All
frozenstages/results/preflightfailures/user-untrackedpaths retained. Shared/deployed/
default/localmodel/PR1467 unchanged; VPN remainsdisabled. No newqualitychart needed:
H29 is a correctness/equality contract, not a modelqualitycomparison.

## H30 prospective: one leaf-capacity intervention (2026-11-24)

User renewed bounded hypothesis testing on 2026-11-24. Historical H29 stop remains
recorded above; no scheduler is recreated. H30 narrows the newly inspected execution
evidence to a causal intervention, without changing the search space or defaults.
H29 first sampled LGBM trial has min_data_in_leaf=29, while its 60-row CV training
fold is internally split into 48 fitting rows. Installed LGBMClassifier native
min_child_samples is 20. Test ONE intervention: min_data_in_leaf 29 -> 20, all other
sampled graph parameters unchanged, on the retained H29 synthetic TRAIN only.
This asks whether this single change suffices to restore useful splits; it does not
prove a universal leaf-size impossibility rule (LightGBM uses Hessian approximations).

Stage: leaf-capacity-probe-20261124 on Ruthenium. Control is retained H29 first-trial
three fold prediction NPZs, never retrained. Candidate is exactly one real threefold
CV (seed42/model104735), no Hyperopt/search/refit/test prediction. Actual LGBM inner
train/eval row IDs, constructor params, tree dumps/leaves and fit times captured.
Gate: 3 valid folds; useful split in every candidate model; mean loss <=.99 control;
every fold <=1.02 control. H29 native loss .4786680228945414 is context only, not an
improvement target. Original control tree dumps were not retained: uniform saved
probabilities do not independently establish its historical internal tree structure.
No fabert/OpenML/outer labels, default promotion or new full-job admission.

One worker, 8 threads, per-fit21.6s, whole CV60s, worker90s+5killgrace (>90 fails),
stage120s/external150s+5; no retries, cap extensions or follow-on leaf-size list.
1498 inherited source/vendor/harness hashes verified unchanged before new files.
Input train-frame.pd SHA ad3e9b322cca33ebd283d1af6d3a63e1d3862fd4c186b4fd9488d9a64ccdf7b8;
train-target.npy ef2f19a9033301445e438930bc84397b6afabe67e1a96175978ca96473f7daf6;
control/evaluation.json ad6a2ec92dc890b614e353c8bf89b9e11c4b4cb0dd156df4b51883e5b461fd3d.
Input is Parquet, exact 90x6 TRAIN generator/dtypes verified; no test data copied.
Initial read_pickle diagnostic corrected before preflight/main, old scripts retained.
Host preflight v1:4pass1fail (33.94s), all3 smoke CV folds completed; strict graph
audit found four omitted defaults in the tiny test fixture. Fixed smoke fixture
only; main historical graph already includes these defaults. V1 scripts/log/artifacts
retained. V2 host5pass17.70s, local4pass1hostskip; actual CV on DIFFERENT60row input/
8tree fixture plus intentional saved-NPZ corruption rejected without fitting.
Main 90row candidate has NOT run before this prospective commit/push.
After completion verify frozen manifest FIRST, independently audit with framework
Python, compare saved audit excluding stage_seconds, check processes absent.
Negative mechanism gate is a completed experiment, not a reason to retry.

## H30 COMPLETE/audited; H31 prospective

H30 STARTED2026-11-24T10:04:44Z, COMPLETE10:05:00Z, wrapper1379889/suite1379890.
All1532manifesthashes FIRST verified, then independent framework read-only audit
EXACT excluding stage_seconds; processes absent. AuditSHA
aa8ad7eb520450cf3239a1e5437c5f78de31c096cd8b7ce93504a99e6b03ea2e.
ManifestSHA b69b82e987052b9cd4bfcad10e09ef3390263d35e184b72261e9f40a58ab33c7;
protocol8026b27c4d98a021e39fa14139b7894d4770b552b90032872431bacb410a3738;
drivere7b0989eecfa969298f3a95c095af699ab3b0aa00f211a4920b040ac9fb03078.
Three actual candidate fits, retained control never retrained. Process13.740341s.
Control fold losses all1.09861228866811; candidate .523451170003591,
.4462692588076324,.4757188309287944; mean .48181308658000593.
All inner fitting rowcounts48; useful2-leaf trees on every fold; bestiterations
92/52/96, actual fit .168376/.204996/.179813s. Prospective mechanism gate PASS.
One leaf-size change suffices on this explored synthetic TRAIN to remove the
uniform-prediction failure. Still worse than H29 native .4786680228945414;
no overall native gain, generalization or transfer claim.

H31 derives a DISTINCT execution-mode intervention: retain min_data_in_leaf29 and
all other graph parameters, switch ONLY use_eval_set true->false. Actual no-eval
LightGBM path uses all60 CV train rows instead48 and normalizes early_stopping_rounds
to None; this existing coupled behavior is explicitly part of the intervention.
Do NOT claim pure row-count causality independent of early stopping. Existing
n_estimators100 remains unchanged (no boosting ceiling increase). One new3fold CV,
no search/other leaf sizes/control rerun/full refit. Same retained H29 TRAIN/control,
H30 result context only, no syntheticTEST/realouter labels.
Stage eval-capacity-probe-20261124; all1500 inherited source/vendor/harness hashes
verified unchanged, only new eval_capacity_probe.py/test_eval_capacity_probe.py.
Observation forwards actual LGBMClassifier.fit, records60 fitting rows/targets,
no eval_set, exactly one time-limit callback, early_stopping_roundsNone, original
constructor params, tree count/iterations and useful splits. No extra fitting.
Gate3validfolds/usefulsplitseveryfold/mean<=.99control/everyfold<=1.02control;
H30/native context NOT adaptive quality targets. Negative gate closes mechanism,
no follow-on toggles/grid/leaf-size list. Same perfit21.6/CV60/worker90+5/stage120/
external150+5, sequentialoneworker8threads, no retries/extensions/defaultpromotion.
Preflight local1pass1hostskip; host2pass16.44s on DIFFERENT60row8tree smoke input,
including actual40row no-eval fits and constructor-row corruption rejected without
refit. Initial orchestration command arrived before immutable copying completed;
log directory absent, no pytest/model process started. Recorded preparation-note;
copy completed and verified before actual preflight. All artifacts retained.
Commit/push this protocol before main launch; freeze hashes, after COMPLETE first
verify manifest then independent read-only audit/exactcomparison/processabsence.

## H31 COMPLETE/audited; H32 prospective disambiguation

H31 STARTED2026-11-24T10:09:33Z, COMPLETE10:09:51Z, wrapper1380893/suite1380894.
FIRST1532manifesthashes verified then separate framework read-only audit EXACT
excludingstage_seconds; actualprocessesabsent. AuditSHA
1d605e7f59f3abde94ad98ce1df413b8b72e4f763ebea42731bef36c7cc026e6.
Manifestc610c601dfcf8d3a08955cb20bb662a3f08b13109d44ed04275d227862b7de6a;
protocold3c910c91d516daea6daf9cd6f07de52fdb35dbf353883f363f9c5b4258c2a93;
drivera56e44fc348f7e24288f3c7c60dcba7e0f30c9a2c0391cff6456ed103452dc24.
Three actual fits at60rows/minleaf29, no eval set/earlystopping, one time callback,
100iterations/300multiclass trees each, usefulsplits onallfolds. Original100iteration
ceiling unchanged. Mean .4826988659034826; folds .5350501317731973,
.44671305074609347,.46633341519115706. MechanismPASS; native .4786680228945414
stillbetter. Stage18.025867s/process15.094709s. No nativequalitygain/transferclaim.

H32 resolves the specific remaining H31 coupled-mode ambiguity. Keep minleaf29,
use_eval_setTrue, identical48row internal training; change ONLY graph
early_stopping_rounds30->None. Existing100iteration ceiling unchanged.
Hypothesis: removing early stopping alone is insufficient to cure uniform predictions
on this fixedcase. Prospective gate3validfolds, no usefulsplits in candidate tree
dumps, all candidate probabilities1/3 and equal retained control within1e-12.
This is a negative-control mechanism test, NOT a minimization/quality search or new
leaf-size/ceiling list. If contradicted, report it without automatic extra runs.
Actual LGBM.fit observations verify48train/12eval rows and exacttargets, eval retained,
only time callback/no earlystop, constructorparams, treecounts/iterationlimit.
No assumption that boosting executes100iterations if no further splits are possible.
ControlH29 retained, never retrained. No H30/H31 candidate refit/test/outer labels.
All1502 inherited runtime/code hashes unchanged. New stopping_capacity_probe.py and
test_stopping_capacity_probe.py only. Stage stopping-capacity-probe-20261124.
Same perfit21.6/CV60/worker90+5/stage120/external150+5, one8threadworker,
no retries/extensions/defaultpromotion/fullpair. Local2pass1hostskip; host3pass16.21s,
different60row8tree smoke (32internaltrain/8eval), actualcallbacks/rowaudit and
intentional callback corruption rejected withoutrefit. All preflight artifacts retained.
Main90rowcase not evaluated before this prospectivepush. Freezemanifest; afterCOMPLETE
verifyfirst then separate read-only frameworkaudit/JSONcomparison/processabsence.

## H32 COMPLETE/audited; bounded causal sequence closed

H32 STARTED2026-11-24T10:13:51Z, COMPLETE10:14:08Z, wrapper1381787/suite1381788.
FIRST all1532manifesthashes verified then independent framework read-only audit
EXACT savedJSON excludingstage_seconds; actualprocessesabsent.
AuditSHA69c6ca5bdd7fe72b2f756b0e89c6dd8e1df80a3c903d48fde5813a38170cba70;
manifest7170bf1edb1e76ee652e800ee9622501b2097e558ed4764f7dff645298075bcf;
protocol52139eb17513943cbb34a1889711e8108b2043ba9ccad17d336fab62d1732576;
driverb8fca557c959ed61cab3b724d09fa959843fd96910f82d9f143f1842530fd5f7.
Stage16.891396s/process14.595655s, allbudgetsPASS. Three48row fits with12eval rows,
minleaf29, early_stopping_roundsNone, only time-limit callback. Each model retained
one boosting iteration/three multiclass trees, allsingleleaf; n_estimators100 is
a ceiling, not a promise of100 usefuliterations. Saved probabilities all1/3 and
matchH29 control within1e-12. Allfoldloss/mean1.09861228866811.
Prospective H32 NEGATIVE-CONTROL mechanism PASS: removing early stopping alone
does NOT cure this case. This is not a successful quality proposal or a failedfit.

The sequence answers the concrete ambiguity exposed by H29:
- H30 smaller leaf requirement alone restores splits on48rows.
- H31 existing no-eval mode at unchangedleaf29 restores splits on60rows.
- H32 only disabling stopping, still48rows/leaf29, does not restore splits.
This supports a training-row/leaf-capacity interaction on the exact explored
syntheticcase. No universal row-count rejection theorem, historicalcontrol tree
dump claim, unbiased generalization, speed improvement or realfabert transfer.
Both working variants remain slightly WORSE than nativeH29 (.4786680228945414).
No quality winner is promoted and no search-space/default/modelruntime is patched.

New results table (mean3foldTRAINCV):
retainedH29firsttrial1.09861228866811; H30 .48181308658000593;
H31 .4826988659034826; H32 1.09861228866811; nativecontext .4786680228945414.
Exact copies of frozen audits are in h30-h32-evidence/h30-audit.json,
h31-audit.json,h32-audit.json. h30-h32-capacity.html rendered after html_preview,
dark/light at360/728-736px; no clipping/consoleerrors. Initial path preview rejected
fragment-only document; passed samefragment inline, no artifact or runtime changes.
These new charts compare syntheticTRAIN only, not outer-test scores.

Continuation assessment: no further DISTINCT mechanism supported by these findings
is admitted now. A smaller-leaf grid, more seeds/data/folds, combined favorable
switches, or larger boosting ceilings would extend this completed screen. A general
pre-fit rejection policy cannot safely follow from a strict2*minleaf row formula:
LightGBM uses Hessian approximations, and no transferable feasibility bound was proven.
H32 resolves the specific stopping ambiguity; another modelrun is not justified
merely by a possible improvement on this synthetic sample. This causal sequence
therefore closes afterH32. All H11/H12/fullfold7 prohibitions remain; no H33/fullpair/
defaultpromotion. No activeworkers remain. The former scheduler was already deleted;
none recreated, no otherhosts/subagents/VPNchanges. Oldsources/artifacts/userpaths retained.

## H33 prospective post-fit structural diagnostic (2026-11-28)

User renewed continuation after H32. New DISTINCT implementation contract:
a completed no-split LightGBM model is a valid evaluated model, not a failed fit.
H32 provides direct tree dumps; uniform predictions alone and a pre-fit2*minleaf
formula are insufficient evidence. Implement a post-fit artifact diagnostic that
walks every tree, validates branch/leaf lineage and metadata, and reports either
completed_no_splits or completed_with_splits. Equal-valued leaves still count as
real splits. Missing/incomplete/corrupt fits are rejected as evidence, never
converted to no-split success. Diagnostic only: preserve existing fitness/selection,
no sampler, defaults, modelruntime, quality threshold or rejection policy changes.

Stage split-structure-contract-20261128 on Ruthenium; stdlib-only driver
split_structure_contract.py plus tests. New immutable18JSON evidence copies:
result/process/audit/threefit dumps for each H30/H31/H32. All3original1532-file
manifests verified before copying; provenance binds sourcepaths and copied hashes.
No dataset/prediction arrays/outerlabels copied, no old models rerun. No model
package imports allowed in CLI (fedot/golem/lightgbm/catboost/sklearn/numpy blocked).
No need to copy or modify runtime/vendor/harness; minimal stage-local source only.
Main gate: classify exactly9retained models, H32all3no-split and H30/H31all6split;
independent recursive traversal must agree with diagnostic counts and all saved
metadata. Zero new fit/predict calls. This tests a diagnostic implementation on
known retained evidence, NOT a new causal/quality/generalization hypothesis.

Preflight local10pass; hostv1 collectionerror due installed examples package
shadowing namespace in minimalstage (no tests/model fits executed). Retained
preflight/test-import-v1.py and contracts-v1.log. Test-only directmodule import
corrected; hostv2all10pass0.08s/local10pass0.02s. Fixtures cover nonzero constant
root, equal-valued split leaves, later-tree split, corrupt headers/branch/ambiguous
node/nonfinitevalue/lineage/emptydump and incompletefit. Main retained9models not
classified before prospectivecommit/push. Freeze manifest before one main launch.
Budget30s stage/external45s+5killgrace; oneprocess/8threadlimits, no modelworker,
no retries/extensions. AfterCOMPLETE verifyallhashesFIRST then separate framework
readonly audit, compare savedJSON excludingstage_seconds, check processabsence.
No fullpair/defaultpromotion/reopenedqualityscreen/scheduler/subagent/VPNchanges.

## H33 COMPLETE/audited (2026-11-28)

STARTED/COMPLETE2026-11-28T18:52:51Z, process1418391. Main stage .208763s;
wholeprocess .470895s, exit0. FIRST all27frozenfiles verified, then separate
frameworkPython read-only audit EXACT savedJSON excludingstage_seconds, independent
recursive counts agree. Processabsence checked. ZERO new fits/predict calls.
ManifestSHAf739de03aa4bb43baa2fb07f6d35acdabbdb84bd888985259d57ca970d0983e5;
protocolSHAd59c06243b5e2b5cc1b0c189efcde1ae6fc8e852d21203b4267209435b8f937d;
driverSHAdcde32020214e7b4ec3bb20bc1aa0629a7ce0539637fdb9a264f86ed07f998c2;
auditSHA95b653ff34e28e1a820ed9618945a22ca5d6c3ab559f574a7068a23ebcda6eb7.
Exact saved audit copy: h33-structure-audit.json.

MechanismcontractPASS: all9retained models classified correctly. H30 fold split
counts276/156/288; H31 298/300/298; H32 0/0/0. Whole-ensemble traversal matters:
a few single-leaf trees do not make an otherwise split ensemble structurally
constant. The diagnostic does not infer completed_no_splits from uniform outputs,
and does not conflate structural no-split with failedtraining. Synthetic fixture
with equal-valued split leaves verifies that distinction; incomplete/corrupt
artifacts fail validation. Existing fitness and selection remain unchanged.

This is a NEW post-fit diagnostic implementation contract against known retained
evidence, not repeated model fitting, a fresh quality result, or a live-observer
integration claim. Implementation is limited to validated LightGBM tree-dump schema.
It cannot tell whether a split ensemble is globally constant due to cancellation,
and it does not provide a safe pre-fit rejection rule or a universal capacity bound.
No new performance/outer/generalization chart is appropriate.

Next-mechanism assessment: no new training hypothesis follows from correct artifact
classification alone. Automatic rejection, repair, or resampling of no-split models
would require a separate justified policy/protocol and evidence of benefit under
budget; H33 supplies neither. Repeating live lifecycle screens merely to emit this
metadata would add training without answering a supported quality mechanism.
Close this diagnostic contract; no H34/fullpair/defaultpromotion or activeworker.
User-untrackedpaths and all oldresults/STARTEDsources preserved; VPN remains off,
scheduler remains deleted, no subagents or otherhosts used. All3reports updated.

## H34 prospective: borrow budget-dependent search dimensionality

User explicitly requested source study of AutoGluon and LightAutoML. Read pinned
AutoGluon64bd5b4b6631da65cadd77860a5b0dbee899f7f3 and
LightAutoML2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a (Apache-2.0).
Source-linked findings and protocol: automl_source_study_20261128.md;
file hashes: automl-source-hashes-20261128.json. No upstream installation/execution.
Other identified ideas (refit learned rounds, validation blending/pruning, explicit
initial defaults, weighted resource allocation) remain distinct from first transfer;
closedH4/H5/H8 policies are not automatically reopened.

H34 adapts LightAutoML's small-budget two-dimensional LightGBM search to FEDOT.
Only colsample_bytree and num_leaves vary for explicitestimated_trials<=30.
Keep existingFEDOT domains .4..1/integer2..256; freeze every explicitincumbent
parameter; keep implicitmodel defaults. No minleaf grid/newtreeceilings/listgrowth.
Above30 helper returnsNone(originalpolicy). Per-builder opt-in diagnostic hook only,
no core/shared/default/model edits. Actual native evaluated and protected by original
.05percent finalselection. FourfixedHyperoptproposals seed104760/model104735.
Stage budgeted-lgbm-space-20261128: actualadapterfactory/Fedot.fit/composer/original
fallback/TunerBuilder/six3foldCV/fullTRAINrefit; suppliedH29nativegraph, no liveevolution/
parenttransport claim. SameexploredH29synthetic90TRAINx6/2categoricals; no test/outer.
Fresh initial probabilities must EXACTmatch retainedH29native3foldNPZs.
Separate qualitygate confirmationmean<=.99native and everyfold<=1.02native.
This is a selected/exploredTRAIN gate, NOT independent confirmation/generalization.
Fourtrial/historylineage/only2varyingparams/allconstructors/19fits/finalreturn audited.
API216/perfit21.6 unchanged; stricterwholeworker90+5/stage120/external150+5.
One8threadworker sequential; no retries/capextensions/fullpair/defaultpromotion.
All1504inherited source/vendor/harness hashes unchanged; H29manifest1505verified.
Local6pass1hostskip; host7pass32.50s with DIFFERENT30row8tree realtuner/fullrefit
and saved-NPZ corruption rejection. Retainpreflight/contracts-v1.log/pytest-v1.
Main90rowcase not runbeforeprospectivepush. Freeze code/data/source-evidence hashes;
afterCOMPLETE verifyfirst then independentreadonlyframeworkaudit/processabsence.

## H34 COMPLETE/audited; H35 prospective AutoGluon refit transfer

H34 STARTED19:27:55/COMPLETE19:28:35UTC20261128, wrapper1419676/suite1419677.
FIRST all1590manifesthashes verified then independentreadonlyframework audit EXACT
excludingstage_seconds/processesabsent. AuditSHA
e882f6b2a60fbbd6de51a548f8e2fb055b29b5235e02e3512a796153341f5ece.
Manifest7fda9a546f6341e9e162aa134844119777c2d714bf168565def840bb5895735c;
protocol318094229bc7bb4ceda95d81834210d080c2bf87a557e579d99c6fb043d057a0;
policy56cd70fc42dd456480739b593eef6da9b42f3cc4a80f45a667b58d1264813879;
driver8ddedb48c646edebb2e399dda1aef1bee570312dafc62b27b10e8e5ef07749fc.
Freshnative .4786680228945414 EXACT retained3foldprobabilities. Fourvalidproposals,
all firstfoldsnonuniform; sixvalidCV/19actualPipeline+LGBMfits/fullTRAINrefit.
Selected/confirmation .4709436642332247, about1.61percentmeanreduction, allfoldguard
<=1.02native PASS. Confirmationfolds .5425327789740445/.4160364225672836/
.454261791158346 versus .5477661711669032/.435590615978777/.4526472815379439.
Selectedcolsample_bytree .7774056314321561/num_leaves94; allotherparamsretained.
API5.416988/process26.719563/stage40.654883s withinbudgets. Actualoriginal.05percent
selection/historylineage returnedtuned. ContractPASS and TRAINqualitygatePASS.
No independentholdout/generalization/productionsearch/fullpair/defaultpromotion.
Exactauditcopy h34-budgeted-search-audit.json.

DistinctH35: AutoGluon persists actualtrainedhorizons for full-rowrefit and aggregates
integerchildparameters with round(mean). Read pinnedbagged_ensemble_model.py
_get_compressed_params; addedsourcehash to source-studyartifact. H34selected
confirmationmodels retained147/102/150trees across3classes =>49/34/50rounds,
round(mean)=44. These are derived RETAINEDrounds, not directlyrecordedbest_iteration_.
Bind counts to selectedconfirmationgraph and rejectpartial/incompatiblemetadata.
One new actualPipeline.fit onall90TRAINrows withselectedgraph, onlyn_estimators44/
use_eval_setFalse. Existingwrapperdisablesearlystopping; no model/sourcepatch.
Notblindceilingincrease:44<=original100. No newCV/tuning/qualityselection.
Observe actual90rowLGBMfit/targets/evalabsent/one timecallback/44iterations132trees,
finiteTRAINpredictions; reloadsavedBooster metadata WITHOUTfit/predict in audit.
No selfloss-quality/outer/speed/generalization claim; correctness/resource only.
Stagelearned-round-refit-20261128, all1507inheritedcodehashesunchanged.
Perfit21.6/worker60+5/stage90/external120+5; one8threadworker/noretries.
Local6pass1hostskip; host7pass15.16s on DIFFERENT30row4round smoke, actualfit/
serialization and corruptedhorizonrejectedwithoutrefit; preflightallretained.
No main90rowrefit beforeprospectivepush. Freezecode/data/parentresult/audit/sourcehashes;
afterCOMPLETE verifyfirst then independentframeworkreadonlyaudit/processabsence.

## H35 COMPLETE/audited; upstream transfer study outcome

H35 STARTED19:34:06/COMPLETE19:34:27UTC20261128, wrapper1420806/suite1420807.
FIRST all1526manifesthashes verified then separateframeworkreadonlyaudit EXACT
excludingstage_seconds; actualprocessesabsent. AuditSHA
c7a0d2761ab7581ddd4863aef7a7822762f25e27e56c15c8929847d29be6c7c3.
Manifestb21841e78810064c90b5cad87b0b448211e66a4cb72cef2dfd0c8bad756748da;
protocol15005c87d145a745fbc33ec55ab96be89ec9444b203e45df3bdd348a337091da;
driver263078e4a866328e646e767a5ee34059c44b640d9aa3eec476c98af576fa5793.
One actualmodel fit90rows/44iterations/132multiclass trees; noevalset/earlystop,
one timecallback. SelectedH34otherparameters retained. SerializedBooster reload
confirmsmetadata; finite90x3TRAINprobs/targets/rowIDs checked. Fit .172997s,
process15.444214s/stage20.429564s allbudgetsPASS. ContractPASS; quality_testedFalse.
Fullrefithorizon uses retainedCVrounds49/34/50=>round(mean)=44, not a newceiling.
Exactauditcopy h35-learned-refit-audit.json.

Requestedsource-studyandfirsttransfers completed: LightAutoMLbudget-dependent
dimensionality(H34) and AutoGluonlearned-roundfullrefit(H35) implemented/tested in
isolateddiagnostics. Pinnedsourcecitations, codehashes, limits and otherreviewedideas
are in automl_source_study_20261128.md/automl-source-hashes-20261128.json.
H34 newqualitychart h34-budgeted-search.html previewed dark/light at736/360px,
thenhtml_render; no clipping or consoleerrors; exploredsyntheticTRAIN explicitly.
H35 is correctness/resource, no qualitychart/selflosscomparison/speedclaim.

Next-step assessment: independent predictive validation remains a separate open
requirement, not evidence already supplied by H35. No automaticH36/extraCVseed/
dataset/fullpair/defaultpromotion is admitted by this boundedsource-transfer study.
H34/H35 are experimentalhelpers, not a live-composition/generalAPIintegration claim.
ExistingpositiveTRAINevidence does not waive priorfullfold7/H11/H12 prohibitions.
No activeworkers/scheduler; oldSTARTEDsources/results/useruntrackedpaths preserved,
shared/deployed/default/localmodel/PR1467 unchanged. VPNoff, no subagents/otherhosts.

## H36 prospective: source-derived TRAIN duplicate-feature applicability

User requests continued AutoGluon/LightAutoML source study, public AMLB analysis,
and experiments. See automl_source_study_20261129.md for complete prospective
protocol/source links and public-results methods. Public 2023Q2 cohorts separated
by budget/version/type; all duplicate keys excluded, finite common folds/task-
balanced metrics, failures reported separately; independent stdlib audit PASS.
Historical ranking is descriptive, not causal evidence or a current FEDOT ranking.

H36 new train-redundancy-20261129: AutoGluon-inspired full-row numeric exact /
categorical partition duplicate filter, strict dtype/missing-mask handling,
TRAIN-fitted fixed output schema. No targets/models/framework runtime imports.
Retained H16 real7413x800 TRAIN only,85categories; all1471sourcehashes verified
before copy. No OpenML/outer read or priorstage repeat. No core/default changes.
Applicability requires >=1 duplicate; zero closes without extra training or data
search. Positive needs separate fold-local predictive protocol, no automaticfit.
Local3pass/host3pass1.27s; hostv1 import-shadowing collection error retained,
fixed with empty package markers only. MainTRAIN scan NOT run yet.
Scan60/stage120/external150+5 seconds/8threads/oneworker/no retries. Prospective
commitpush then freeze hashes then run once; verify manifest before separate
read-only audit, compare saved result and check processes. Scheduler remains
absent; no subagents/otherhosts/VPN change; all old stages/user-untracked preserved.
## H36 audited schema failure; distinct H37 prospective learner contract

H36 prospective64562832; all12manifest hashes verified after FAILED. Original
schema gate incorrectly equated85post-FEDOT inferred categorical features with
pandas category dtype: actual rawTRAIN784float64/16uint8,zero categorydtype.
No STARTEDpatch/rerun. Scancompleted1.167081s/process3.630475s/0model fits.
New sibling read-only audit independently verified saved numeric mapping, all
columnsignatures/inputhash/process bounds. Audit9008d4236fb2597201ea6c5f4f66a96f2f0287c8684f69fa9903bbb8a333200e;
localh36-schema-audit.json. OriginalstageFAILED, numericresultverified only.
V179/V242/V324/V398 duplicateV157; allfiveconstant. No nonconstant numericdups.
Categoricalpartitions onfabert NOTtested; old stage/sources unchanged.

H37 follows LightAutoML constantfilter plus this evidence: NEWstrictfit-local
constantpruning, then actualDIRECTLGBM pairedfirstTRAINsplit42 (4942/2471).
Two fixed100tree/8thread/modelseed104735 fits; existingmulticlassmin_child_weight1,
otherwiseLGBMdefaults. Sameparams/rows; candidate drops only constants learned
fromfitpartition, missing+value retained. No .999 rule/HPO/outer labels/corepatch.
Separatemaxprobdelta<=1e-12preservationgate; reportrecomputedTRAINlogloss without
qualityselection/generalization/speed/API/fullpairclaims. Perfit21.6/stage90/
external120+5seconds,oneworker,sequential,noretries/newthresholds/folds.
Local2pass/host2pass6.20s distinctsynthetic4roundpair+corruptionrejection; artifacts
retained. MainrealTRAINpair not yet run. Detailedprotocol/sourcecitations in
 automl_source_study_20261129.md. Commitpush/hashBEFORElaunch; afterterminalverify
manifestTHENseparatereadonlyaudit/processabsence. No default/fullpairadmission.
## H37 COMPLETE/audited; constant-pruning transfer closed

Prospectiveea394907 pushedbeforelaunch; STARTED2026-11-29T11:57:14Z,
COMPLETE11:57:29Z. ALL18manifesthashesFIRST then independentframeworkreadonly
auditEXACTexcludingstage_seconds; processabsence/exit0/notimeout verified.
Manifestdf70e579a1b53f921166c8143919f322a8121885bee2865079a0ad586a22d801;
audit2f1434dda69405256dab8589143920cfe5efb7fdc43e770b8f3031d657a267af.
Localexacth37-constant-pruning-audit.json. Fit-onlyconstants V157,V179,V185,V242,
V324,V398:800->794features(.75%),4942fit/2471validationrows,7classes.
Two actualDIRECTLGBM100round/700treefits:2.146832/2.060101s; stage14.658496/
process17.002107s withinbudgets. Bothlogloss.9201189122864996/maxprobdelta0.0.
Correctness+preservationPASS; NOqualitygain/generalization/speed/APIintegration.

Next mechanism explanation IMPLEMENTED/TESTED read-only: canonicalize savedtree
splitindices tofeaturenames, compare every700trees andusedfeatures. Unit test
acceptsrenumbering/rejectsthresholdchange. All700semantic trees EXACT,661used
features same,noneof6removedfeatures used. New siblingreadonlyauditSHA
cdcd4a2a7aa37929561256bab60b908b0e1f593884a9172273a1873ae04e0dd2;
h37-semantic-audit.json localcopy;0newfits/predictions;frozenstageunchanged.
Learneralreadyignoredconstants, so observedbenefitlimitedto .75%inputreduction.
Close this boundedtransferbranch: no justified additionaltraining from these
results; no nearconstantthreshold/fold/ceiling expansion/fullpair/defaultadmission.
Continuedsource-study/publicAMLB findings andlimitations in
 automl_source_study_20261129.md. Publicmetrics neverused for adaptivetrainchoices.
Noactiveworkers/scheduler/subagents/otherhosts; oldstages/useruntrackedpreserved;
VPNoff/shared/default/localmodel/PR1467unchanged.
## H38 prospective: AutoGluon skew-normalized linear representation

User renewed iterative source-derived efficiency work on problematic AMLB tasks.
Read AutoGluon LinearModel: fit-only |skew|>.99 -> normal QuantileTransformer;
ordinary numericfeatures remainStandardScaler. Fixed numeric-role adaptation,
no importedAutoGluonruntime/no featureexpansion. DistinctfromH37constantcleanup.
Detailedprospectiveprotocol/sourceSHA/citations:automl_source_study_20261130.md.

Newskew-quantile-20261130/Ruthenium, retainedfabertouterTRAINfold6 only.
All18H37manifesthashesverifiedbeforecopy. Sixfreshsequentialdirectsklearncells:
standard0/1/2thenquantile0/1/2; same3foldsplit42/4942fit2471validation.
Median/statistics/quantilesfitONLYtrainrows, targetsneverusedbytransform.
SameLogisticRegressionC1/lbfgs/maxiter1000/tol1e-4/n_jobs8/modelseed104735;
quantile_seed104769/threshold.99fixedfromsource; no thresholdsweep/newceilings.
Gateallvalid/converged/active,meanloss<=.99control/everyfold<=1.02control;
efficiencygate additionallysumcandidatecelltime<=1.25control. No nativeCatBoost
superiority/independentgeneralization/fullAMLbclaim. Noouterlabels/newtaskselection.
Measuredcell45/wholeprocess60+5/stage390/external420+5seconds,noretries/extensions.
Local2pass1.66s/host2pass28.35s distinctsynthetic120rowactualfit+readonlyaudit/
corruptionrejection. MainrealTRAINnotrunyet. ProspectivecommitpushTHENfreezehashes
THENlaunchonce. AfterterminalmanifestFIRST/separatereadonlyaudit/JSONcomparison/
processabsence. Negativeclosesfixedproposal;positiveNOTautomaticfullpair/default.
NoSTARTEDpatches/shared/localmodelchanges/subagents/otherhosts/scheduler/VPNchange.
## H38 audited negative; H39 prospective model-importance pruning

H38 COMPLETE2026-11-29T22:12:06Z(localNov30). ALL17manifesthashesFIRST then
separatereadonlyauditEXACT/processesabsent. Audit1f8195202078a485c1d9fba6a758f48d040119521d37ef318acd73e115f226ae;
localh38-skew-quantile-audit.json. Sixactualfits/probabilityreconstructionPASS;
standardCV2.7497416934->quantile2.3276582318(-15.3499%) butallcandidatefolds
hit1000iterations, runtime1.938567x>1.25. Overallquality/convergence+efficiency
gatesFAIL. Stage81.458872/process106.508277s,budgetsvalid. FixedproposalCLOSED,
no maxiter/threshold/solver/foldexpansion orfulljob/defaultadmission.

DistinctH39 borrows LightAutoML ImportanceCutoffSelector(cutoff0) using retained
TRAIN-onlyH37selector. Same4942fit/2471validationrows,800->661positivegainfeatures,
all100treeLGBMparamsretained. No validationlabelsusedbyselector/nofullAMLbclaim.
NEWABBAfouractualfitcontrast, freshcontrols mandatory; sameperfit21.6/8threads,
worker40+5/stage180/external210+5seconds,noretries/featurelists/ceilings.
Qualityguardloss<=1.01control,withinvariantexactprobs; efficiencyrequiresBmedian
work<=.9A andchargedselector+5*B<=5*A. ChargeMAXfreshAwork+MAXselectionloadtime;
5fits fixedworkloadprojection, notactualsearch orpermissiontoextendbreak-even.
Local2pass/host2pass4.66s distinctsyntheticmodels; mainnotrunyet. Fullsource
citations/protocol inautoml_source_study_20261130.md. Commitpush/hashBEFORElaunch;
afterterminalmanifestFIRST/separatereadonlyaudit/processabsence. Shared/default/
localmodel/PR1467/oldstagesunchanged; no subagents/otherhosts/scheduler/VPNchange.
## H39 COMPLETE/audited negative; paid-selection guard implemented

H39 STARTED2026-11-29T22:18:58Z/COMPLETE22:19:31Z(localNov30),prospective70a456db.
ALL24manifesthashesFIRST then separatereadonlyauditEXACT/processesabsent.
Manifest92c699661f6450602a338954d11f43803bb1c51de69356e77bf8b5eacac441bb;
audit8a5feafba97ca544c64bb512d3aa4190912e54dfc7261d36b94ca30048721d93.
Stage32.915337/process37.413341s/exit0/notimeout. Fouractual100round700treefits,
800->661features(-17.375%); exactprobabilitiesacrossABBA+retainedH37control,
loss.9201189122864996. QualityguardPASS, efficiencyFAIL: medianwork1.837394->
1.689237s(-8.0635%,below10%gate). Chargedselector2.099836s; fivefitprojection
9.186972->10.546020s(+14.7932%). Break-even15fits isarithmeticNOTnewadmission.
FixedproposalCLOSED,nocutoff/fitcount/foldexpansion/fullAMLb/defaultpromotion.

Next operationalmechanism IMPLEMENTED/TESTED: purepaid_selection_admission guard
requiresfinitecosts/explicitfixedfitcount/10%workreduction/selectoramortization/
remainingbudget. SevenlocaltestsPASS.02s includingunamortizedselectorandbudget
boundaries. Appliedtohash-boundH39audit:DECLINE,0newfits/predictions.
Remaining9.186972s is equal-baseline comparisonallowance,NOTactualAPIclock.
h39-paid-selection-decision.json is posthoccostdiagnostic,notH40qualityexperiment.
No justified furthertraining/fullpair ontheseclosedproposals. Ten mainfits in
thisiteration(H38six,H39four),separatepreflightsretained. All3reports/source-study
updated; shared/default/localmodel/PR1467/oldstages/useruntrackedpreserved.
Noactiveworkers/scheduler/subagents/otherhosts;VPNoff.

## H40 prospective: paid calibration to fit quantiles into the fixed allowance

User explicitly requested time-bounded quantiles. H38 remains CLOSED; H40 is a
new stopping mechanism from AutoGluon LinearModel's100iteration paid calibration
and one warm-start continuation. Same representation/C1/lbfgs/tolerance/1000max,
no sweep. Both new standard and quantile controls use the policy, six interleaved
fresh processes on retainedfabertTRAIN3foldsplit42 only. Equal7.1911199996s/cell
(historicalH38controlsum*1.25/3),1s reserve,20% continuation safety. Clock charges
preprocessing/calibration/continuation/prediction/arrayserialization. No quality
feedback to allocation. Measured overshoot fails; extrapolation is not hard
cancellation. Originalworker60+5/stage390/external420+5s safety limits unchanged.

New bounded-prediction gate: meanloss<=.99control/everyfold<=1.02control, all
measuredcells withinallocation and sumcandidate<=1.25newcontrol. Intentional
nonconvergence reported separately, NEVER relabels H38 as passing. Detailed
source citations/protocol:h40-budgeted-quantile-protocol.md. Local5PASS9.63s,
host5PASS (retainedpreflight/contracts-v1.log); actualsyntheticfits/reconstruction
and timing/coefficient corruption rejection, no main data before admission.
Commitpush/freezehash BEFORE launch; terminalmanifestFIRST then independent
readonlyaudit/processabsence. No fullAMLB/defaultadmission, outerlabels, shared/
localmodel/oldstage changes, subagents, otherhosts, scheduler or VPNchange.

## H40 COMPLETE/audited negative; H41 prospective single-pass clock stop

H40 prospective9245de48; STARTED2026-11-30T11:33:15Z/COMPLETE11:34:08Z.
All26manifesthashesFIRST then separateframeworkreadonlyauditEXACT excluding
stage_seconds/processesabsent. Manifestf4265d9f2c9bd7f09c9004aa8c86373ced38d3b2c7ba8ad5748edde9d21d41e1;
savedaudit88744600ec47f25b2e57172ce01f51f82bf19b18057bb0e02e906f1277fcb07d;
readonlyc9c10aab53f57aa36b00b5c82d7aad58fb8924391fe82aeaee8106af9d19fc0e.
Localfullverification+h40-budgeted-quantile-audit.json. Stage52.784652/process
56.350284s,exit0/no timeout. Ninefitcalls/sixcells: candidate118/122/115iters,
meanTRAINCV2.7497416934->1.1368994138(-58.6543%); allcandidatefoldsqualityPASS,
nonconverged intentionally. Candidatecell7.315405/7.168873/7.196274s; first/third
exceed7.19112allowance. Summedstandard10.961099/candidate21.680552s=1.977954x.
Budget+efficiencyFAIL; fixedH40proposalCLOSED,no continuation-cap adjustment.

Derived/implemented DISTINCT H41: actualSciPyaccepted-iteration wallclock stop,
ONEsklearnfit/no calibrationfit/warmrestart. Worker-local scopedcallback using
supportedStopIteration returns lastvalidcoefs/status99; records everycallback/
optimizerentry/coefficients. Noinstalledruntimepatch/noextraobjectivecalls.
Evidence H40's15-22iterationcontinuations cost1.57-1.83s, defeating linear
prediction; no unique fixed-overhead attribution. New controls BOTH usecallback;
sixnewprocesses/interleaved3folds, retainedTRAIN/samefeatures/modelparams only.
Control<=7.19112s;candidate<=min(7.19112,1.25freshcontrolclock),onlyclockread.
Reserve1s; all measuredclocks/qualitymean1percent/everyfold2percent/runtime1.25
required. Callbackchecks acceptediterations,notpreemptiveline-search/startup;
overshootFAIL. Original60+5/390/420+5s safetyceilings unchanged/noretries.

Detailedprospective:h41-deadline-quantile-protocol.md. Local3PASS2.51s/host3PASS,
actualtinyfirstiterate-stop/EXACTuntimedcontrol/readonlycorruptionrejection;
synthetic96x5seed104772,notmainTRAIN. Commitpush/freezehashBEFOREnewmainlaunch;
manifestFIRST/readonlyaudit/processabsenceAFTER. No outerselection/fullAMLB/
APIintegration/defaultclaim, no oldstage/shared/localmodelchanges/subagents/
otherhosts/scheduler/VPNchange. H38/H40 convergence semantics remain distinct.

## H41 COMPLETE/audited negative; H42 prospective dispatcher mechanism

H41 prospective145750d9,STARTED2026-11-30T11:42:47Z/COMPLETE11:43:34Z.
All37manifesthashesFIRST+fourinstalleddependencyhashes, separatereadonlyaudit
EXACT/processesabsentincludingoptimizerworkers. Manifest8510eae7d198669cda88da67d8fb17e10e34b5f8b80a7f1dcb8fbd579429b686;
savedauditaf1aae83a669871986b3951e1cbaf193c4acc7be69fc844e2e0ed1219a77befc;
readonly0551f9a8fcda7da6401c599dbbc590786138321e8980d6aa7023f3564c06e80c.
Localh41-deadline-quantile-audit.json. Stage46.941958/process50.270811s,exit0.
Sixactualfits, candidateeachONEiteration/status99/lastvalidcoefsretained.
TRAINmeanloss2.7497416934->1.8774155597(-31.7239%),qualityPASS. Candidatecells
4.839314/4.770858/5.547212s versus4.906900/4.461870/4.358974allowances:twoFAIL;
combinedtime1.380178x>1.25. FixedH41proposalCLOSED,nocap/reserveextension.
Optimizerentry4.568803/4.447600/5.254983s minusprep2.035194/2.035633/2.010742s
shows2.41-3.24s dispatch/import/setup beforeoptimization; notsolelyspawncost.

Derived/implemented DISTINCT H42: executeONEactualmultinomialtask via scoped
joblibthreading backend in sameprocess, preserve8nativeBLAS/OpenMP/n_jobs8 and
H41callback. Ninefixedfreshcells: PROCESS-standard,THREAD-standard,THREAD-quantile
per3folds; extra threadstandard control mustEXACTmatchprocessstandard coefficients
andprobabilities. Separates dispatcher effect fromincrementalquantilecost.
Candidatebudget<=min(7.19112,1.25freshPROCESScontrolwork);onlyclockread; measure
allbackendsetup/prep/fit/predict/artifactcost. Reportratio toTHREADcontrol also;
no claim quantilesalonearefaster. Same1percentmean/2percentperfoldqualityguard,
allcellbudgets and1.25PROCESSruntimegate, no hardrealtimeclaim. 60+5/390/420+5s
safetyceilingsUNCHANGED/oneworker8threads/sequential/noretries. Fullprotocol:
h42-threaded-quantile-protocol.md. Local2PASS1.28s/host2PASS7.07s onDIFFERENT
synthetic102x5seed104773; exactcontrol/PID/threadcounts/corruptionrejection.
Mainnotrunyet; commitpush/hashBEFORElaunch. No fullAMLB/API/defaultadmission,
outerselection/shared/localmodelchanges/otherhosts/subagents/scheduler/VPNchange.

## H42 COMPLETE/audited PASS; next transform-only optimization tested

H42 prospective84ce2049, STARTED2026-11-30T11:48:49Z/COMPLETE11:49:44Z.
All43manifesthashesFIRST+installeddependencyhashes, separateframeworkreadonly
EXACTaudit/processesabsentincludingoptimizerworkers. Manifest146db68a910b73310794e85530390f5cd1500f4497c6a6e3700d907373b1ad37;
savedauditeeb6408aa4c76cb8f0ef508db7ae6b428d37ee2da71a2806c4f896f84362ad5d;
readonlyf352a7e757f5b33cfc718213aaf49afe24bf17ac09b5a9c43aba1b5c5887d124.
Localh42-threaded-quantile-audit.json. Stage54.711584/process59.103456s,exit0.
Nineactualfits; all quality/resource/bridge/efficiency gates PASS.
PROCESSstandard11.244708s/meanloss2.7497416934; THREADstandard3.390507s/SAME
loss+EXACTallprobabilities+coefficients. THREADquantile11.588593s/mean1.8157103280
(-33.96797%); combinedratio1.030582<=1.25/sumallowance14.055886s. Perfoldwork
3.824799/3.928453/3.835341<=4.667128/4.703425/4.685333s. Candidate297/313/337
iterations/status99/budgetstop, nonconverged intentionally; no convergenceclaim.
Quantile vsSAMEthreadbackend cost3.417953x: dispatcher savings fund quantiles,
NOT proof quantilesarefaster. All8nativepools/PIDsameiffthreading audited.
No fullAMLB/API/default/nativeCatBoostsuperiority/independent-generalization claim.

Next distinct source-cost opportunity IMPLEMENTED/TESTED: skip standard-scaling
776-780columns that normalquantiles immediatelyoverwrite. New pure experimental
selective_quantile_transform.py reusesSAMEfitstats/quantiles/roles. Local2PASS.58s
exactoutputs/missing+infinite+extremevalues/schema/stateinvariance; syntheticonly,
0modelfits/0realTRAINreloads. No runtime gainclaim/hostmainlaunch or H42patch.
Further integration needs its own prospectiveAPI/fullbudgetcontract, not an
automatic fullpair or more qualitysearch. No pendingworkers/scheduler/subagents/
otherhosts;VPNoff/shared/default/localmodel/PR1467/oldstages/useruntrackedpreserved.

Readable findings:quantile_budget_findings_20261130.md. New H42-only chart
h42-quantile-time-budget.html checked736/360light/dark and rendered; train-only
labels/bridgecontrol/candidateallowance explicit. No previouschart repeated.

## H43 prospective full benchmark authorized, 2026-12-01

User requested the whole benchmark and parallel source research. Fixed plan:
39classification tasks (official small+medium+large),10folds,baseline/candidate,
780NEWjobs/3hosts,260jobs perhost,1h8c/sequentialworker. Full protocol and exact
membership:h43-full-quantile-protocol-20261201.md/h43-full-quantile-plan.json.
Both share copiedH29runtime, paidpolicy/portfolio disabled, explicitmodel+tuner
seed104729+fold. Only candidate enables isolated quantile-logit hook; no graph
forcing. Eligibleonlyexactprimaryscaling->multiclasslbfgslogit, trainedFLOATroles,
original modelparams retained (no new maxiter default), operationcap<=7.19112s
and actual remainingpipelinebudget. Clock scope never changes graph/cache IDs.
Other tasks/graphs/solvers retain originalpath. No outer scores for adaptation.

New host integration tests7PASS17.83s: realpipeline/FedotAPI/adapterfactory/
serialization/rolefilter/binaryparity/cacheidentity/queuecoverage/budgetfailure.
Localpure2PASS/host-onlyskips due existingpyarrowDLL failure; no depsinstalled.
Initialhost4PASS32.31s+factory1PASS22.78s retained. Syntheticactualparent/callee/
adapter/liveevolution/tuning/refit/predict bothPASS104.310133/105.744351s<=120;
30x3probs/labelsvalid, finalscaling+lgbm both. Initialtransportfailed127before
training because newharness lackedvenvlink; fixedONLYnewlink, retainedfailed
paths, testednewpaths. Finalclockscopefix separately tested afterthatlifecycle.

Queues are committed/hashed before launch; no retries/STARTEDreuse/capgrowth,
mainoutercomparison deferred to fixed terminal artifacts. Failure counts and
activation counts separate from quality; no automaticdefaultpromotion. Full
comparison will take days, not yet results. Shared/default/localmodel/PR1467,
oldstages/useruntrackedpreserved;VPNoff/no subagents/schedulerrecreation.

Continuedsourceanalysis: AutoGluon inference-time admission accounts for shared
ancestor costs. Implemented separatepuredependency_latency.py,5testsPASS.04s,
zero fits/realdata. LightAutoML bounded regularization-path checkpointing studied
but no C-list expansion admitted. Details:automl_source_study_20261201.md.
These ideas are NOT inserted into H43's frozen candidate.

## H43 full paired benchmark STARTED on three hosts, 2026-12-01

Prospective implementation/protocol commit d997a3f651fbb88da56306666b0bb80c2ac5746b
was pushed before launch. All 1508 common runtime hashes were reverified on each
host, and all 39 task names/OpenML IDs were matched against the frozen harness
small/medium/large YAML files. Final preflights: Ruthenium 7PASS/17.83s,
Copper 7PASS/44.99s, Dysprosium 7PASS/38.30s. No dependency installations.

Per-host immutable manifest includes runtime and retained preflight evidence:
- Ruthenium: 1570 entries, b61086083c869ecdf8e92d078c13bd35107fcb066d14f347e17e7ed3c57c72f7.
- Copper: 1518 entries, 71bde88e1c680f9ab2cccfc756389186776190a36694c9cb4e85c712319383b8.
- Dysprosium: 1518 entries, fd68ccfac7d0fc9ecf0be0a5eed8a631f94627733e74ce5e5e39923bbe834a56.

Queues STARTED 08:17:24 / 08:17:34 / 08:17:39 UTC respectively, 260 jobs each.
Suite PIDs 1462252 / 1621978 / 1360139. At 08:18:06 UTC, actual framework
children 1462290 / 1622100 / 1360183 were alive on Australian baseline,
blood-transfusion candidate, and car baseline (all fold0). Exactly one framework
child per host; each parent and child uses the expected isolated PYTHONPATH
(child prepends harness); no operation-default overlay. Exclusive run caches
exist; no QUEUE_FAILED or job terminal marker at that inspection.

Full comparison remains RUNNING: 780 jobs, 39 tasks x 10 folds x two arms.
No quality result claimed, no outer scores consulted for adaptation. The frozen
persistent queues advance without retries; roughly 11 days at full training
budgets, up to 12 with wrapper allowances. Runtime and started artifacts remain
immutable. No scheduler recreated, no subagents, VPN remains off.

Machine-readable provenance: h43-full-quantile-deployment.json and
h43-full-quantile-startup.json. Subsequent terminal audits must verify manifests
before reading results, report failures/missingness and activation separately,
and check process absence. New source research stays outside H43: dependency
union inference-cost prototype has five passing synthetic tests; no claimed
model-quality or actual latency gain.

## H43 status inspection 2026-12-03 10:18 UTC: Copper stopped on disk quota

Read-only inspection verified all frozen manifests FIRST: Ruthenium1570,
Copper1518, Dysprosium1518 entries, original manifest SHA values unchanged.
Snapshot counts: 191 COMPLETE, 13 FAILED, two active jobs, and one additional
STARTED directory interrupted before the benchmark child launch. Thus 204/780
jobs have terminal per-job markers; COMPLETE is the runner's basic validity
check, not the final independent probability/paired-quality audit.

Ruthenium:68 COMPLETE/1FAILED, medium.higgs.fold2.candidate active; real
framework PID2444018. Dysprosium:71 COMPLETE/0FAILED,
medium.nomao.fold2.baseline active; framework PID2422137. Both queues are alive
and logs were advancing at inspection. Copper:52 COMPLETE/12FAILED,
QUEUE_FAILED with OSError(122,'Disk quota exceeded'); no matching stage
processes remained. medium.bank-marketing.fold2.candidate has STARTED but no
process.json: suite traceback fails opening run.log before subprocess.Popen.
This is a prelaunch interruption, not an active training job or valid result.

Failure evidence: Ruthenium Albert fold1 baseline reached the external3900s
guard (3900.225085s, SIGTERM exit-15), no score artifact. Copper guillermo
fold0/fold1 BOTH arms have child exit137/Killed (parent exit0); kernel/OOM cause
not proven. Four kr-vs-kp/segment fold2 jobs report SQLite locking protocol;
three fabert/adult jobs report Disk quota exceeded; adult fold2 baseline
reports RecursionError. Do not equate any of these with infinite outer loss.

Copper queue stopped at run.log creation. Stage jobs occupy70GiB by du; the
filesystem still reports269029855985664 free bytes, which does not establish
available user quota. quota utility is absent; nothing installed. Need resolve
the user's storage quota and define an explicit continuation for ONLY unstarted
jobs in a NEW immutable stage before the full780 can finish. No old stage
restart, failed-job retry, deletion, source patch or automatic continuation was
performed. Current11-12day full-suite estimate is no longer reliable with one
shard stopped. No outer scores were consulted or candidate changes selected.

## H43 status 2026-12-07: all three queues stopped on disk quota

At16:47UTC all frozen manifest hashes and all4606 listed files were verified
FIRST (1570/1518/1518). All three QUEUE_FAILED markers report OSError122,
Disk quota exceeded; no matching queue/benchmark/framework processes remain.
Counts:257 COMPLETE markers,22 FAILED markers,3 additional STARTED directories
interrupted at run.log opening BEFORE subprocess.Popen;498 jobs never started.
279/780 have terminal per-job markers (35.77%). COMPLETE still means runner
validation, not independent probability/quality audit. No outer scores read.

Ruthenium89complete/5failed/1prelaunch,165notstarted; Copper52/12/1,195notstarted;
Dysprosium116/5/1,138notstarted. QUEUE_FAILED mtimes respectively:
2026-12-04T01:52:27Z,2026-12-03T02:37:00Z,2026-12-04T19:10:35Z.
Dysprosium's STARTED/log timestamps precede its queue-failure marker; no claim
that training ran during that interval. Frozen runner traceback is at opening
run.log, before creating that job's benchmark subprocess.

Read-only du -skc: jobs116883153/73394600/97667023KiB, of which exclusive per-run
caches115125968/72425377/93061213KiB. Caches total about267.6GiB and account for
most allocated stage-job space; this is allocated size, not the user's quota
limit. Old archives/results/cache evidence were not deleted or modified.
No queue restart, retries, source edits, VPN change or scheduler creation.

The full benchmark is infrastructure-blocked; no reliable completion ETA or
full-suite quality conclusion. Continuation requires sufficient storage/quota
and a separately frozen queue for ONLY498 never-started jobs; this inspection
does not authorize deletion or repetition of any STARTED job. Machine-readable
snapshot:h43-status-20261207.json. No new model-efficiency claim.

## H43 storage-only continuation admitted 2026-12-09

User explicitly authorized deleting caches and continuing experiments. Verified
all original manifests and zero workers, recorded282 exact per-run cache
inventories, then removed ONLY jobs/*/cache under the three known H43 stages.
Freed allocated287347113984bytes (~267.6GiB); all retained regular-file
path/size/mtime records unchanged (3159/2688/3467), all original source manifests
verified again. Proof:h43-cache-inventory-20261209.json and
h43-cache-cleanup-20261209.json. UTC cleanup2026-12-08T21:22:03/17/26Z is
December9 Moscow date. No old results/logs/history/source/archive removal.

New immutable copies quantile-full-continuation-20261209 each inherit all1508
common runtime entries byte-for-byte. Explicit fixed lists165/195/138 total498
exclude EVERY original job directory, including failed/prelaunch cases. Same
host/order/model+tuner seeds/native runtime/candidate flag/budgets; no new
quality hypothesis, outer adaptation, reruns or cap extensions. Cache remains
enabled during a job; the NEW runner removes only its exclusive cache after
worker exit, result validation and process-absence checks. Retains inventory
and CACHE_REMOVED evidence. First recognized quota/no-space/locking error stops
the new queue immediately. Source/adapter/vendor/model/defaults unchanged.

Local tests8PASS/3POSIXskips; each host11PASS (Ruthenium.52s,Copper.93s,
Dysprosium.51s). Includes fake-subprocess success/error lifecycle proving
cleanup after exit, retained predictions, no retries, immediate storage stop;
all arithmetic/path/symlink tests; ZERO model fits. Existing full integration
tests are not repeated. Upload helper's historical ram-v2..v7-only path regex
rejected upload before network/write; used established explicit Python payload
transfer into NEW validated stage instead. No approval rejection or runtime
failure involved. Full protocol:h43-continuation-protocol-20261209.md.

Main continuation not launched at this prospective entry. Commit/push before
frozen per-host manifests and launch. No scheduler/subagents/VPN changes.

## H43 continuation launch and Copper derived-cache mechanism, 2026-12-09

Prospective d8fa28e171e818f6f577af8696800682d97ab3bf preceded all three launches.
New1561-entry manifests: Ruthenium8ce172cc5c7433e5db6e06ebd8b4a2b93793af4e868404b98306e7666723652b;
Copper cbf8abe3d82efecc2b9b3a758ac03a6368adf7ce7d384c4d620a8c544a7fccf2;
Dysprosium4274d729be00b0f0920af0ecd2a4cae6563d1244f38912ae782a8b1aaba75299.
Queues STARTED21:26:39/49/51UTC onDecember8 (December9 Moscow),165/195/138jobs.
At21:28:08UTC Ruthenium actualframework2812321 onhiggs fold3 baseline and
Dysprosium3104658 onnomao fold4 candidate alive with isolated PYTHONPATH/nooverlay.

Copper first NEW bank-marketing fold2 baseline failed BEFOREframeworklaunch:
OpenML _cache_compressed_file_from_file->open(data_pickle_file,'wb')->EDQUOT.
Parent24.299160s/exit0 invalid,0fits inferredsource/traceback; emptycache removed.
New immediate-storage-stop gate worked; no laterjob consumed. All1561manifest
hashes verified then read-only failure audit, no stageworkers. Frozenstage/source
unchanged. Evidence:h43-copper-storage-failure-20261209.json.

Diagnostic(no model fitting): existing dataset_1461.pkl.py3 alone returnedEDQUOT
on nontruncating write-open; a new neighboring3MiB write+fsync passed.26existing
deriveddatasetpickles checked,25passed/1failed. Deleted ONLY failing derivative
under user's cache authorization and rebuilt via installedOpenML from unchanged
Parquet, network prohibited. Rebuilt2037531bytes EXACTSHA26766820df2b73b3f500e1528910afb5ef1e8c7483d26d1227d21232f03d6de0,
rawSHA8a8bc2a12d8151da589f24d01e990a3690fc4259727a9797a24be4ae748b056c
unchanged; nontruncating write-open nowPASS. No claim about unique NFS/kernel
cause, modelquality, newfit or outerselection. Early metadata probes used wrong
OpenML-version argument names and were corrected via installed signatures;
they fitted no model. Narrow du timed out, so no whole-root scan/deletion.

Derived prospective Copper-v2 queue194 NEVERSTARTEDjobs: excludes BOTH original
H43 and firstcontinuation directories; no bank-marketing retry. Same1508runtime,
models/flags/seeds/order/budgets, new diagnosticrunner exclusion-list support.
Protocol:h43-copper-v2-protocol-20261209.md. Commit/push/tests/hash BEFORElaunch.
Otherhosts remain running and untouched.
Copper-v2 preflight:11PASS1.54s; all26 existing derived dataset caches now pass
nontruncating write-open. Local8PASS/3POSIXskips. No model fits in these checks.

## H43 continuation RUNNING on all three hosts, final check2026-12-09

At2026-12-08T21:39:00/01Z (December9 00:39 Moscow), exactly ONE actual framework
worker per host, isolated child PYTHONPATH with expected harness prepend and no
overlay. Ruthenium2812321/higgs fold3 baseline; Dysprosium3104658/nomao fold4
candidate; Copper673368/guillermo fold2 baseline. All three active queue stages
have STARTED and no terminal queue marker; logs advancing. Active queue sizes
165/138/194 total497 including current jobs. Original282 directories and the
first new failedCopper job remain excluded; no STARTED stage/source restart.

Copper-v2 prospectivefd55b1eae8bc30426527b309990d7c1e2b67027b pushed BEFORElaunch.
STARTED21:38:08Z, suite673109, manifest1562entries SHA
08e898845028f64807c221c32f5e6d2c8c458b630b76a010918dc4dc7b676054;
runner5cb9084562533e29eda71d8df9457b8439702debc14be1229b684fafaa5bdb41;
protocol9c036700bce60f5bb31d04173e86a19b4d4933f52a4b03eec1af679dd229875d.
All1508 inherited runtime entries unchanged;11preflight testsPASS and26derived
OpenML caches write-openPASS. Only added prior-stage exclusions in diagnostic
queue; same model/core/vendor/adapter/candidate and1h8c constraints.

Proof:h43-copper-v2-deployment-20261209.json and
h43-continuation-live-20261209.json. Automatic post-job cache cleanup enabled
on all new queues, with inventory/protected result retention/process checks.
A single initialCopper failure remains explicit, not treated as modelquality
or infinite outerloss. No final comparison claimed; no outer-score adaptation.
All three reports committed/pushed; user-untrackedfiles/oldrawdata/archives/
shareddefaults/PR1467 preserved. VPN unchanged, no subagents or scheduler.

## H43 status2026-12-09 evening; Ruthenium remaining-only continuation admitted

At18:17UTC all seven original/continuation manifests verified FIRST. Cumulative
331 COMPLETE/28 FAILED per-job markers;3 original prelaunch interruptions.
Copper-v2 and Dysprosium running, one actualframework each, logs advancing.
Ruthenium continuation stopped11:47:17UTC after vehicle fold4 candidate hit
external3900s guard (3900.173487s, parent-15). Strict process-absence guard saw
PID3134274 and stopped before cache cleanup/next launch. Historical PID identity
not captured; do not infer a specific worker/tracker. Now PID absent and full
named-PYTHONPATH scan finds no stage processes. Frozenruntime/logs unchanged.

Automatic cache removal records:19 Ruthenium+1 Copperfirst+29 Copperv2+30
Dysprosium=79, with zero retained terminal caches except failedvehicle before
manual cleanup. Under existing authorization removed ONLY that515497984logical
byte exclusive cache AFTER process absence; inventory/proof in newstagepreflight.
No recurring quota error in the currently running Copperv2/Dysprosium queues.
Full snapshot:h43-status-20261209-evening.json. No outer scores accessed.

Newstage quantile-full-continuation-ruthenium-v2-20261209:145 NEVERSTARTEDjobs,
excludes original95+firstcontinuation20directories. Same1508runtime and EXACT
Copperv2-tested diagnosticrunner5cb9084562533e29eda71d8df9457b8439702debc14be1229b684fafaa5bdb41,
tests954180940516ebc80b1702d493a7cc14235c77274193bdb7f794aba6a9ef3447.
Historical11PASS1.54s reused (no codechange); new no-fit admission verifies
original hashes/list/disjointness and process absence. No training reruns or
cap changes, strict process guard preserved. First job vehicle fold4 BASELINE
was never started, not a repeat of failed CANDIDATE. Protocol:
h43-ruthenium-v2-protocol-20261209.md. Commit/push before newfreeze/launch.
Copper/Dysprosium continue untouched; quality/aggregate analysis deferred.

## H43 Ruthenium145-job continuation STARTED2026-12-09

Prospective6dbdf4e78f50da44cfc806b0136c5fa84de8936c pushed before freeze/launch.
Manifest1520entries SHA d8e82188aec8335799f2667f73010cad01cfd9379f29f2ca7ec0f3515c807341,
all1508 inherited runtime hashes unchanged; runner/test hashes match tested
Copper-v2. Protocol2172457569b7551e12c7df470909675b11746bd467ba9e4535aa5dcccbd6ec2e.
STARTED18:21:14UTC/suite3149130, firstvehicle fold4 baseline. At18:22:02UTC
actualframework3149170 alive, one worker, isolated expectedPYTHONPATH/nooverlay,
exclusivecache/log present, noQUEUE_FAILED. No failedjob repeated, guards and
budgets unchanged. Deployment/startup JSON:h43-ruthenium-v2-deployment-20261209.json
andh43-ruthenium-v2-startup-20261209.json.

All three hosts now running. Last full snapshot18:17UTC has359terminal job
markers (331COMPLETE/28FAILED),3oldprelaunch interruptions and418remaining jobs
including active ones. Completed markers are basic runner validation, not final
independent probability/paired-quality audit. Auto-cleanup79records plus manual
removal of the last failedvehicle cache; no outerquality result/adaptation.

## H43 progress on December 12, 2026 at 02:50 Moscow time

All eight stage manifests and their listed hashes passed verification. The three
current queues each had one FEDOT child. Across 780 planned jobs, 552 passed
the runner checks and 33 failed. Three earlier jobs stopped before launch,
three were running and 189 had no job directory. We found no duplicate job
directories across stages on any host. Both arms passed for 273 task-fold pairs.
No completed or failed job retained a cache directory.

Of 275 successful candidate jobs, 37 recorded at least one completed fit with
active quantile columns across six datasets. All 275 had operation logs.
These events include intermediate search fits and do not establish which
pipeline was returned. No outer scores were examined. The full paired quality
audit remains pending. See h43-status-20261212.json for the host snapshot.

## H43 final paired audit · December 17, 2026

All 780 positions accounted for after checking the eight frozen manifests.
734 valid, 43 failed and 3 interrupted before launch. The last Ruthenium
job timed out with no jobs left. No benchmark workers remain. No retries.
364 matched folds cover 38 tasks. Both arms failed all guillermo folds.
Saved probabilities reproduced all primary metrics within 0.00001.

The candidate showed no aggregate benefit. Equal-task multiclass logloss
was 0.595982 baseline and 0.596031 candidate. Binary AUC was 0.870505 and
0.869830 respectively. Search activated quantiles on 57 valid candidate
runs but none returned the eligible graph. Keep defaults unchanged.
See [the full audit](h43-final-20261217.md) for missingness, time, activation,
per-task regressions and links to the 780-job ledger.

## H44 · prospective composition audit · 2026-12-17

Two schema examples (candidate vehicle and fabert fold 0) showed a displaced
linear leader and a search with zero recorded ordinary generations. Test
whether a strictly better recorded scaling → logit graph was lost at final
selection. Freeze all ten folds in both arms of the six H43 tasks with active
quantile telemetry (Shuttle, vehicle, Jannis, Volkert, fabert, segment).
Use composition history through final_choices only. Count distinct finite
UIDs, missing scores, ordinary steps, prior archive leadership, and final
lexicographic (TRAIN validation logloss, complexity) minima. Any strictly
better eligible tuple flags selection for investigation. Keep missing histories
separate. Check exact parameter overlap with embedded subgraphs as a cache
risk indicator. Telemetry cannot identify individual UIDs. No outer scores,
training, tuning, retries or defaults. One read-only collector per source
host, 120 s each. Require frozen hashes, final archive UID, exact independent
reconstruction and all 120 positions. Three local synthetic tests passed.

### H44 result and H45 protocol · 2026-12-17

H44 archived [120 positions](h44-selection.csv). Both collectors passed
hash checks and exact read-only reconstruction with no workers left.
117 histories (114 complete jobs plus three incomplete jobs) all returned
the exact recorded minimum and final archive UID. Three histories were
absent. Among 57 complete candidates, every best recorded scaling → logit
had strictly higher internal logloss than the winner. Three had led earlier
on vehicle. Six of nine fabert candidates had no recorded ordinary step.
No evidence of a dropped better recorded linear graph. Unretained offspring
are outside this audit. H44 ledgers on Ruthenium and Copper respectively
have SHA256 d1e77216e76b03f2a6b1498b6da0024031b3a44fa420f315166b15aa49a59071
and a2253bdfa62f7b5c1ec7ae5d33578116baa2f89da64a4f3343c7c1c3d24c2265.

25 of 57 complete candidates contain matching parameters in standalone
and embedded linear blocks. H45 tests whether a structural key can transfer
a fitted model between two contexts with different semantics. Historical
cache contents are unavailable. Use the unchanged H43 runtime on Ruthenium,
one synthetic TRAIN matrix (104801, 180 × 5, three classes), stratified
three-fold split 42, seed 104735, real PipelineObjectiveEvaluate. L is
scaling → logit and N adds knn. Five fresh processes run cold LN, shared
LNLN and NLNL, then isolated LNLN and NLNL. Separate fitted operations
and predictions by graph eligibility in the isolated evaluator, keeping
preprocessing common. Test for wrong model class or representation and
maximum probability change above 1e-8 on the second graph. Require cold
and split semantics, split agreement within 1e-12, verified warm hits,
row IDs and independently recomputed loss. No outer data, selection by
score or historical attribution. One worker, eight threads, 10 s per fit,
unchanged 7.19112 s hook, 90 s whole process including imports (host smoke
took 56.59 s), 480 s suite, external 510 s. No retries. Local 4 passed,
one host-only skip. Host 5 passed including warm L on different data.
Only process watchdog settings changed after smoke.

### H45 result and H46 protocol · 2026-12-17

H45 completed on Ruthenium in 123.516 s. All 1512 entries passed verification
before an exact separate read-only audit, with no remaining workers.
Manifest bf74faee7e86097251849fc1c62c5092cb426acf849a496f6034dabc0befbff9,
audit 1e5586ff6d6e72d40763324f508ad3422544ed40a6c4beed62d9b632f2bba6b6.
Both shared-cache orders gave the second graph the wrong model on all
three folds. L first transferred quantile logit into N (maximum probability
change 0.8). N first suppressed all quantile fits in L (change 0.387289).
Separate operations and predictions restored exact cold predictions in
both orders with warm hits. The cold winner did not change. This proves
an evaluator-level hazard of the experimental hook. Historical incidence,
quality impact and integrated search protection remain unknown. No runtime
or default changes. The first exclusive protocol write encountered the
inherited H43 file before launch. The H45 protocol has a separate filename.

H46 tests a distinct selection risk in frozen GOLEM. Full-batch tournament
requests return the UID-unique list in order. Adjacent crossover pairing
drops an odd tail above size one. Replay every H44 extended and ordinary
snapshot in recorded order, with reversal as sensitivity only. Use actual
Selection, ReproductionController.reproduce_uncontrolled and Crossover
with crossover disabled, identity mutation/evaluation, real SingleObjFitness
on UID proxies. Request all distinct parents once. Compare to moving a
worst tuple to an otherwise unused tail when strictly worse. Require
unchanged even and singleton batches, identical slots, unique parents,
no lost best tuple after protection. Count lost best tuples and strictly
lost primary scores separately. Any recorded-order loss supports exposure
risk. This is a counterfactual, actual requested sizes and pairings are
unknown. No offspring fitness, training or outer data. One process per
host, eight threads, 120 s each on Ruthenium and Copper. Local 6 passed
with one skip, both hosts passed 7 tests on fixtures. No historical
population passed through these operators before protocol freeze.

### H46 result and H47 protocol · 2026-12-17

Both H46 manifests (184 entries each) verified before separate read-only
audits of UID lists and scores. No remaining workers. Results SHA256
24df9f098a15f33dfc307623e61c1d8d114979bb92a019dcb0f3795da2ca07b6
and 4ae1d113f8ac938f7e1736fc8d929ebebc9b17da822cdd493ef1444db0cdbe9b.
395 recorded snapshots across 117 histories, 221 odd, no duplicate UIDs.
Under full requests the unused tail cost the best tuple five times
(four complete jobs, one incomplete) including two strict quality losses
on vehicle. Reversing order gave 67 and 55 respectively. The score guard
preserved the best tuple with the same slots. These are possible parent
batches, not observations of actual pairings or descendants.

H47 asks whether always excluding a worst parent can sacrifice distinct
root operations. Reuse H46 recorded-order selections only. Keep at least
one best tuple, then maximize distinct root operation names, then omit
a worst remaining option, preferring the original tail on ties. Require
same slots, even and singleton parity, exhaustive leave-one-out optimality
and no reduced root count versus either control. Count strict gains versus
each. Root count is a structural proxy. No claim about prediction diversity
or quality. No fits or outer data. One read-only worker per host, 60 s,
no retries. The first local exhaustive fixture exposed overprotection of
tied leaders (0,0,1 with roots a,a,b). Corrected before freezing. Both
tests now pass locally and on both hosts including all 9,330 assignments
of three score levels and two roots at sizes 1 through 5.

### H47 result and H48 protocol · 2026-12-17

Both five-file manifests and independent omission checks passed. No workers
remain. Result hashes fe8adba2aa81e91bb15631939034248ba595ad89efd3e6388835fbde34b72202
and 2e239112a811728f093ec50db5064c4a899930c0faca27e4ebdc3307ac78dcec.
Among 395 snapshots the score-only guard reduced root richness in 35.
The family guard retained a best tuple and at least the original root count
throughout, gaining one root in six vs original and 39 vs score-only.
Restricting to 278 snapshots with another ordinary generation gives only
two gains over original (both arms of segment fold 8). Terminal snapshots
overstate the immediate opportunity. No prediction benefit established.

H48 tests the interpretation of H46 against observed lineage. One schema
example was inspected on vehicle candidate fold 0. For every transition
to a recorded ordinary generation trace never-before-seen retained UIDs
through intermediate parent operators to the preceding population.
Separate carried UIDs from new descendants, stop at older or unresolved
branches. Any descendant of a replay-omitted tail refutes deterministic
exclusion for that transition. Check all five best-at-risk cases, adjacent
position and even tails for context. Absence of retained descendants cannot
prove lack of mating. No model fits, real outer data or further scoring.
One 60 s collector per source host. Two tests passed locally and on each
host for carryover, stale/missing parents and intermediate crossover.

### H48 result and H49 protocol · 2026-12-17

Both five-file manifests and separate lineage reconstructions agreed.
No unresolved branches or remaining workers. SHA256 results
8e0970f6774aa2b4a9a6fe301ce14c1dcf4eac5c1f24be23251c35c882e88ae0
and 24cb557f5224f3cc1d267c2feb0412870b380b9362bdc939ecefe6292e4fdd12.
In 156 odd transitions, 23 last and 93 penultimate UIDs had new retained
descendants. In 122 even transitions counts were 77 and 72. All five
at-risk leaders persisted, one had a new retained descendant. Deterministic
exclusion is contradicted. Missing descendants remain compatible with
failed reproduction, filtering, partial batches and other mechanisms.

H49 checks the alternative explanation that last parents are simply
weaker. For all 278 transitions stratify by primary TRAIN score versus
the adjacent parent (strictly lower, higher, equal), separately for odd
and even batches. Count discordant pairs, complete-only sensitivity and
task breakdown. Evidence against that explanation requires fewer last-only
than adjacent-only descendants in the stronger odd stratum, also among
complete jobs, without the same direction in stronger even batches.
Descriptive only given repeated jobs, datasets and generations. Two
local and two tests per host passed. No fits or outer data. One collector
per host with 60 s cap.

### H49 result · 2026-12-17

Both five-file manifests passed before the separate read-only checks.
Results matched exactly, with no remaining workers. SHA256 outputs
045ade1f3d4624aac2acd764f3d708d42f5089a13150f3ab892d332d58a1e1fa
and 827dbedfec2de65fec396f6faa863e3333a761ec18cb578a79cde259c1cc19cd.

When the last UID had strictly lower primary TRAIN loss than its neighbor,
64 odd transitions had 4 last-only vs 21 neighbor-only retained descendants
(10 both, 29 neither). Complete jobs alone gave 4 vs 20 in 63 transitions.
Vehicle contributed 37 transitions (0 vs 11), segment 27 (4 vs 10).
The stronger even stratum had 11 vs 3 in 46 transitions (21 both,
11 neither). The directional check passed. Primary rank alone cannot
account for this observed pattern. Repeated folds and arms, variable
requested sizes, ordering, filtering and survival preclude a causal estimate.
No observed lineage identifies every attempted pairing. These histories
cannot establish that changing parent exposure improves model quality.

H44–H49 close the retrospective investigation of this contrast. Keep
the cache partition and root-aware guard experimental. A live evaluation
would need to record actual selection requests, pairings, failed offspring
and retained descendants at equal fit counts before assessing internal
quality. No new full benchmark or default change is admitted.

## H50 · live parent pairing · prospective protocol · 2026-12-17

H49 located the stronger odd-tail contrast on vehicle and segment.
Run one original → guard pair on each corresponding H43 host, Ruthenium
and Copper. Use only the OpenML fold 0 TRAIN rows, in split-file order
(task 53, 761 × 18, and 146822, 2079 × 19), sorted class encoding.
Both arms share this explored TRAIN data, internal stratified three-fold
split 42, seed 104810 and model seed 104735. No outer evaluation.

Use the 1508-file H43 runtime in fresh copies, without the quantile hook.
This bounded experimental driver uses actual GOLEM Selection,
ReproductionController.reproduce_uncontrolled, one-point Crossover,
single-change/add Mutation and FEDOT PipelineObjectiveEvaluate. It controls
population replacement and evaluation counts directly. No full GPComposer,
AMLB job, search caches, tuning or final refit. Five starting pipelines
use scaling before logit, knn, dt, lda and rf. Allow scaling, normalization
and PCA, at most four nodes and one classifier. Three generations each
retain one elite and four fresh children. Shuffle the five requested
parents with the same per-generation seed. Original keeps returned order.
The sole intervention is H47 family_guard before pairing. Max six proposal
batches per generation for duplicate, shape and mutation rejection. An
invalid CV stops the stage. No replacement fit or restart.

Require 17 unique evaluated graphs and 51 Pipeline.fit calls per arm,
initial probability agreement within 1e-12 for float64 and 1e-5 for float32, verified pair and mutation
lineage, recorded rejected proposals, retained UIDs, recomputed internal
logloss and complexity, and final best tuple. A mechanism pass requires
a changed pairing and zero omitted unique best tuples in the guard.
A quality signal requires at least 1% lower best mean CV logloss on **both**
tasks at equal fit counts. This screen cannot establish generalization.
One worker and eight threads per host, 15 s per fold, 240 s per whole
arm, 510 s suite, external 540 s. No additional seeds, folds or retries.

Local smoke passed one test with one host-only skip. The synthetic 90-row
one-generation guard preflight ran 27 fits on each host. Initial checks
failed at LDA because the independent calculation took logs in float32.
The corrected checker retains the probability dtype for clipping and
uses double precision for logs. Both read-only audits passed on the
original artifacts, with six crossover children and one changed pairing
per host. Cross-host LDA differences motivated the explicit float32
tolerance for the main within-host initial comparison. All scripts and
fixtures retained. No main TRAIN fit before prospective push and freeze.

### H50 result and H51 protocol · 2026-12-17

Protocol 2e8db817 was pushed before both launches at 11:10 UTC.
Both suites retain FAILED markers from the post-fit checker. All four
workers finished. All 1515 hashes per host were verified before inspection.
The original checker clipped at 1 instead of sklearn's 1 minus dtype epsilon.
At LDA probabilities equal to one, mean loss differed by up to 3.23e-8.
The first separate auditor restored upper clipping but omitted the float64
log conversion and stopped. The second applied both corrections without
changing thresholds, stage files or predictions. It reproduced every
fitness and checked all histories, pairings, accepted offspring, row IDs,
classes and retained UIDs. No extra fits. No workers remain.

| TRAIN task | Original logloss | Guard logloss | Original / guard worker seconds |
| --- | ---: | ---: | ---: |
| vehicle | 0.4921448132 | 0.4921448132 | 24.77 / 22.47 |
| segment | 0.0999002283 | 0.1104976588 | 37.82 / 32.25 |

All arms evaluated 17 graphs and made 51 eight-thread Pipeline.fit calls.
Initial predictions matched exactly within each task. The guard changed
two of three pairings per task and avoided one missed unique leader per
task. Eleven graphs overlapped per pair. Mechanism passed. Quality failed
on both tasks (tie and 10.608% higher loss). On vehicle both kept the
initial scaled LDA. On segment original child 13 combined parents 10 and
12, giving RF a normalized combination of PCA and scaled features. The
guard paired the elite RF instead of RF parent 12. It kept the initial RF.
Observed times are not speed evidence. Keep defaults unchanged.

Ruthenium and Copper manifest SHA256 respectively
1220f5d20d0e5cdad3ef2e531cd0deb221c73b04773ccdd3dc2a3208d87d97e0
and ba4cd15cbd2980cdae71d8adae9705cb6b58dea6b6e302583fd348d56ce64452.
Separate audit SHA256 bd83c89b361c25c24ae49ac766740c074e2f3134084f4ce5b03854df70637e28
and 2aabe85c4c11f89ad03ddd3c5541c42987b482616edb00b520dcc3bf90e0eefc.

H51 tests whether displaced same-model parents are predictively redundant
with the carried elite. Use all H50 rounds in which the initial tail was
the elite and guard excluded another parent of the same root model.
Require the same two graph IDs, validation rows and exact probability
arrays in both arms. Prespecify material disagreement as mean per-fold
total variation ≥ 0.01 and each fold ≥ 0.005. Count argmax changes
separately. This post-H50 diagnostic tests a mechanism using existing
internal predictions. It cannot establish causal offspring value.
No new training, outer reads, seeds or parameter changes. One 60 s
worker per host. Two tests passed locally and on each host.

### H51 result · 2026-12-17

Prospective e295fd5d. Both hosts verified all 109 pinned inputs, then
reproduced the saved results exactly with the separate read-only command.
No workers remain. SHA256 outputs on Ruthenium and Copper respectively
bfbfc581a080f102abcbd4285d994e90b56e167d2bc794ed850dc17fb0ea3c5e
and dca6bc91c37158c81f01be1366e4abaca6a65b88bc9ee5db212ee2dc5491ef29.

Each task had one qualifying transition in generation three. In both
cases the omitted graph added normalization after scaling. Matched
graphs had identical probability arrays across arms. Comparing the elite
to its alternative within each task gave mean total variation 0.00000335
for vehicle LDA and 0.00071188 for segment RF. No predicted class changed
over 761 and 2079 rows respectively. Neither met the disagreement gate.

The alternative RF was a parent of the original segment winner. Nearly
identical predictions do not establish that these graph structures are
interchangeable for crossover. These two examples cannot identify a causal
effect for a particular mating. H50 gives no basis to adopt the guard or
expand the benchmark. All data comparisons used internal TRAIN predictions.
Looking up task IDs also displayed historical H43 score lines in the run
logs. Those scores played no role in task choice, pairing or evaluation.

## H52 · structure and usable crossover points · 2026-12-19

H51's same-model alternatives differed by an internal transformation.
Test whether pairing structurally compatible but different preprocessing
subtrees produces more distinct unseen direct children than either the
recorded pairs or maximum structural distance. Freeze all six pre-mating
H50 snapshots per task (vehicle, segment, both arms, three generations).
Topology is reconstructed from each saved graph ID and must round-trip
through the frozen FEDOT adapter. No fitness or labels in pair selection.

Compare all 15 two-pair matchings of five parents. Start with the recorded
order and break ties by enumeration order. Distance sums symmetric set
differences of preprocessing subtrees. Compatibility counts different
nonleaf preprocessing subtrees of identical branching shape across mates.
Use the actual GOLEM one-point operator with every possible cut instead
of a random draw. Hold depth and node limit at four, require one model,
valid graphs on both sides, exclude the evaluated prefix, and deduplicate
within a matching. Count unique reachable direct children before mutation.
Record the maximum over all matchings as a descriptive ceiling. Require a
strictly higher total for compatibility than both controls on each task.
Repeated populations are dependent. This does not measure trained quality
or the probability of drawing a child. No fit or historical job replay.

Local 3 passed and one host-only skip. Each host passed 4 tests including
a separate artificial pair with real crossover. One worker per host,
eight threads, 120 s total per host, no retries. Frozen runtime and input
hashes, saved cut records and a separate read-only recount are required.

### H52 result and H53 protocol · 2026-12-19

Both 1521-entry manifests passed before the read-only recount, no
workers remained. H52 result hashes on Ruthenium and Copper respectively
0b5348791bd97ac3398b748721394ee8eeea8cdb95ebff9c4425b10e7bf4c162
and ab99a667d9d824ee317c2f00dc770ec9c880803fc3f4d6d5a9856e5061c68241.
On vehicle the six within-snapshot counts summed to 2 recorded, 3
distant and 3 compatible. Segment gave 2, 4 and 3. Compatibility missed
the gate. In every first and second snapshot even the best of 15
matchings yielded zero new direct children. Root swaps can merely exchange
the parents. Primary transforms are excluded as cuts in this operator.
The first snapshots have identical preprocessing throughout.

H53 changes the crossover itself. Exchange the entire set of input
branches between the two classifiers, even when incoming arities differ.
No new model or transform parameters. Rebuild and verify both children
with the same adapter and node and depth limits. Require preservation of
each head and the other parent's complete input forest. Test the same
12 snapshots. Compare recorded pairs with frozen H52 direct children
before mutation. Require strictly higher total unique novel count for
each task and at least one new child in each second snapshot at the
recorded pairs. Separately maximize unique novel count over all 15
matchings, keeping the first maximum. Compare that upper bound to H52's.
Count a graph only once per snapshot and exclude each arm's evaluated
prefix. No quality claim. No fits. One worker per host, eight threads,
120 seconds, no retry. Local 2 passed with one skip. Both hosts passed
3 tests including a distinct unequal-arity adapter fixture.

### H53 result and H54 protocol · 2026-12-19

H53 passed the structural gate. With the recorded pairs, whole-forest
exchange gave 9 versus 2 novel children on vehicle and 11 versus 2 on
segment, summed within snapshots. Even optimal pairings produced none in
the first snapshot. The second yielded 1 per vehicle arm and 2 per segment
arm with recorded pairs. Best matching totals were 12 and 14 respectively
versus the H52 one-point upper bound of 4 on each task. All input forests
and classifier heads verified. Both 1526-entry manifests and read-only
audits passed, no workers remained. Result hashes on Ruthenium and Copper
c2cdb60565aa1b6576a6f52f1e1fd178d47c88d1d94ede6da3642ce046e6b983
and c848f076b923b589cd1d1f2447fda0503c21408744c78615dac40d797ed9c58f.

H54 asks whether the additional structures improve TRAIN quality.
Use only children exclusive to full-forest exchange relative to all H52
cuts in their source snapshot. Remove graphs evaluated in either H50 arm
and deduplicate across snapshots. This leaves 12 vehicle and 17 segment
options. Take 12 per task, prioritizing recorded pairs, then H53 maximum
novelty matches, then other exclusive children. Within tiers prefer less
represented classifiers, then generation, original before guard and saved
graph order. No selection using new scores.

Compare one fixed portfolio of 12 fresh evaluations plus the five common
starters with the 12 original H50 descendants plus those same starters.
Reuse all archived control predictions after row, class, loss and complexity
checks. Each portfolio represents 17 graphs and 51 fold fits. Only 36 new
fits per task. H50 populations and results are known. This is a retrospective
portfolio comparison, not a new independent evolution or causal test.
H50 fold 0 TRAIN only, same IDs and features, stratified split 42, seed
104735, no caches, tuning or outer data. Require a 1% reduction in best
mean logloss versus H50 original on both tasks. Separately count individual
1% improvements over each classifier's scaled starter. No expansion.
One worker and eight threads per host, 15 s per fold, 240 s per worker.
An invalid CV stops that host. No retries. Verify saved probabilities and
recompute logloss with two-sided clipping and float64 logs. Local
3 passed and one host-only skip. Both hosts passed 4 tests including
three real synthetic fold fits on separate data and float32/64 endpoint
checks. No real H54 candidate was fitted during preflight.

### H54 result and H55 protocol · 2026-12-19

Both 1582-entry manifests verified before exact read-only audits of 36
new fits and 51 control fold artifacts per task. No workers remain.
Result SHA256 on Ruthenium and Copper respectively
448a860cc58583353e2de18126ed1ce08841bf1a666dbf8aad42fd653a0abb6f
and 2589f3af732208b9e1aff8a1ecccfe538c4fa89b7ffed788a27c473c76191ccd.

| TRAIN | H50 original | H54 transfer | Reduction | ≥1% vs own scaled head |
| --- | ---: | ---: | ---: | ---: |
| vehicle | 0.4921448132 | 0.4912627534 | 0.17923% | 1 of 12 |
| segment | 0.0999002283 | 0.0962568804 | 3.64699% | 4 of 12 |

H54 missed the joint gate. Both winning heads used parallel normalization
and scaling. Vehicle logit came from recorded guard pairs at generation
three. Segment RF came from the maximum novelty matching on that same
snapshot. A transferred graph on segment need not help every classifier.
Parallel PCA and scaling gave KNN 2.97658 versus 0.56068 scaled.

H55 asks whether duplicating standard-scaled features instead of mixing
two representations preserves the result. For each of the two H54 winners,
use a new isolated diagnostic interception after merging the branches.
Check their order and replace the entire normalization block with a copy
of the scaling block for training and prediction. Require unchanged width,
exact duplicate blocks, altered features and exact fold IDs. No unmodified
classifier refits. Keep classifier, model seed 104735 and split 42 fixed.
Compare to saved mixed probabilities and the archived scaled starter.
Require mean CV loss within 1% relative of mixed on each task. Separately
test ≥1% improvement over scaled and report disagreement. This is a
descriptive ablation of selected TRAIN graphs. No statistical equivalence
or causal claims about split selection or regularization. Three fold fits
per task, one worker per host, eight threads, 15 s per fold, 120 s total.
No further variants, external data or retries. Local 2 passed and one
skip. Both hosts passed 3 tests, including a distinct synthetic 90-row
three-fold run checking input block identity and width.

### H55 result and H56 protocol · 2026-12-19

Both 1589-entry manifests verified before exact read-only audits.
Three additional fits per task, no remaining workers. Results SHA256
7929ead66efbdc75e8acfd256231e34ba68563f688faf5ee6689f80aea1744ec
and 25f5ee90f981688e9709d2d40f7e1ca03d3764b24e77bc4f94d961d8bb82bcdc.
On segment RF, duplicate scaling gave 0.09621542 versus mixed 0.09625688
(0.043% lower, two changed classes). On vehicle logit it gave 0.45889809
versus mixed 0.49126275 (6.588% lower, 13 changed classes). Thus the
one-percent agreement test failed on vehicle in the favorable direction.
Both beat their own archived scaled single-branch models by more than 1%.
Widths varied with fold preprocessing and matched within each comparison.
The results do not isolate RF sampling effects.

H56 tests a specific explanation for the vehicle logit result. Duplicating
a block X yields the same row inner products as a single block √2 X.
For L2 logistic regression the two equivalent parameterizations admit the
same logits and minimum penalty. Finite optimization may still differ.
Use one actual scaled branch and apply this fixed factor at the classifier
input, without changing classifier parameters or model seed. Verify each
unmodified block against the H55 input, half width, and Gram discrepancy
below 1e-10 relative to the maximum absolute reference entry (floor 1).
Require mean loss within 1% relative and mean total variation below 0.01
on every validation fold. Same vehicle TRAIN split only. One Ruthenium
worker, eight threads, three 15 s fold fits, 120 s total. No repeats,
parameter search, extra folds or RF extrapolation. Local 1 passed and one
skip. Host 2 passed including a separate synthetic three-fold run.

### H56 result and H57 protocol · 2026-12-19

H56 passed on vehicle. The 1604-entry manifest
92ab0dc74e4b9cb0daf56a31c61e4cef052538a9788afff2357b7e3ad4d1c2cd
verified before an exact read-only audit. Result SHA256
0c2ef616e0f8bac63036cd4007c5e647f471b14429fcf535392b15f8df4df2f8.
Three fits in 21.87 s overall, zero remaining workers. Width fell from
36/58/36 to 18/29/18. Maximum relative Gram discrepancy was 4.86e-16.
Fold losses 0.427324, 0.450570 and 0.498723 averaged 0.45887241 versus
0.45889809 for duplication, a relative change of −0.00560%. Maximum
fold mean TV was 0.000883, with zero changes in predicted class. This
supports the compact representation for this logit input. Finite solver
differences remain. No RF, speed or generalization conclusion.

H57 asks whether nominal structural diversity can share evaluation
without removing distinct parents. In each H50 original then H54 fresh
archive (29 unique graphs), route each graph to the first seen signature.
Replace only a raw normalization followed immediately by scaling with
raw scaling, even inside parallel inputs. Preserve head, branch
multiplicity and every other transform. The continuous affine identity
may break under preprocessing, finite precision or classifier decisions.
No quality or predictions enter the routing. Recompute all TRAIN scores
and compare held-out internal predictions with the actual earlier record.
Require ≥3 skipped graphs per task, same best graph with first-tie rule,
absolute relative change ≤1% for each routed loss, mean TV <0.01 and
zero argmax flips on every fold. Report hypothetical fold savings only.
Separately count lost raw and distinct effective novel H53 children across
all edges if later equivalent parents were removed in each H50 snapshot.
This measures reachability before mutation. It does not simulate survival.
No fits or new data. One worker per host, eight threads, 60 s per task,
no retries. Three tests passed locally and on each host.

### H57 result and H58 protocol · 2026-12-19

Both 1634-file manifests verified before exact read-only audits. No
workers remained. Ruthenium and Copper results SHA256 respectively
4f662fe6726237f78d26c0a0644085d75f45e952da0bfa6100cddfe362fc0d33
and e034c341751589bba29bded8f04a84492797e2838a5957aece02be078c828bc8.
H57 failed on both tasks. Reusing the earlier score would have skipped
21/87 vehicle and 24/87 segment fold evaluations while retaining the
same archive winner. But for DT with parallel PCA the substitution
changed 66 and 30 classes and altered loss by −4.8004% and +1.3158%.
Even without PCA the DT discrepancies exceeded 1%. Both KNN matches per
task were exact. Segment logit and RF changed one and four classes.
Thus these signatures are unsafe as general fitness cache keys.
Removing later matching parents would have dropped one parent in each
vehicle second snapshot, losing zero reachable direct transfers over all
edges. No segment snapshot contained a matching pair. No actual pruning
or savings, and no isolated attribution to column order or roundoff.

H58 tests structural distance in donor selection at fixed recipient.
Enumerate all five recipients in each of six H50 snapshots per task.
For each recipient consider the four other full input forests from H53,
deduplicate identical children and exclude graphs in that arm's evaluated
prefix. Use H52 symmetric subtree difference before the exchange. Compare
the nearest and farthest remaining distances, averaging actual child
losses over distinct tied children. Use only recipients with at least two
distances and archived scores for every novel option, including middle
distances. Count each identical recipient and two extreme child sets
once. Recheck all 46 graph records per task against their three TRAIN
fold probability files. For overlapping IDs use original H50 before
guard and report any score mismatch. H54 adds only disjoint graphs.
Require at least two distinct contrasts, a geometric mean far/near
loss ratio ≤0.99 and more far wins than losses per task (tie tolerance
1e-10 on the ratio). Report coverage. No new fits, no proxy scores,
no extension of H54. Archive coverage, dependent snapshots and known
TRAIN results limit inference. One 60 s worker per host, eight threads,
no retry. Three tests passed locally and on each host.

### H58 result · 2026-12-19

Both 1688-entry manifests verified before exact read-only audits of
138 archived TRAIN fold files per task. No worker remained. No shared
graph score discrepancy above 1e-10. Ruthenium and Copper SHA256
798f36d5e457089eb686fe6ab4b5ac8f4a3fe0661ca4ae08f7539dfb98126748
and 4a67301cf97ca4e9331a15eed7b3a2b895529e159c153d5b7e09a75d8f787479.

| Task | No distance range | Incomplete | Duplicate | Included | Far/near geometric mean | Far wins / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vehicle | 20 | 2 | 3 | 5 | 1.048547 | 3 / 2 |
| segment | 18 | 8 | 2 | 2 | 1.057854 | 1 / 1 |

H58 failed both gates. All three vehicle wins were the same very small
LDA loss difference (0.49214526 to 0.49214518) across three distinct
recipient graphs. The farthest transfer increased vehicle logit loss
by 25.14% and DT loss by 1.29%. Segment RF increased by 11.91% and LDA
changed by under 0.001%. With tied distances, comparisons average over
distinct children on each side. The small, dependent, coverage-selected
sample cannot establish a general advantage for the nearest donor either.

H52–H58 support whole-forest exchange as a way to increase reachable
structural diversity. They do not justify ranking mates by maximum
distance, merging fitness by affine equivalence or enabling a new default.
There were 81 new real TRAIN fold fits across H54–H56, excluding synthetic
preflight. H52, H53, H57 and H58 used no fits. No outer evaluation.

## H59 · capacity of fixed FEDOT graphs · prospective 2026-12-20

Pause evolution. Use one new AMLB diagnostic job per classification task
in [the plan](h59-stack-capacity-plan.json), OpenML fold 0 only, 39 tasks,
seed 104729. Assign by task index modulo three to the H43 hosts. Keep
the original parent, task loader, encoder, caller, callee and FEDOT core.
Only the child exec.py in new copies runs a fixed graph experiment.
H43's 780 jobs and all earlier screens remain closed. No optimizer,
portfolio mode, quantile hook, tuning, retries or new tree limits.

On three stratified TRAIN folds (shuffle seed 42) and full TRAIN, fit a
FEDOT Pipeline with three primary boosters (CatBoost, LightGBM, XGBoost)
and a logit root. No scaling branch. Capture the actual parent matrix
supplied to logit on fit and prediction. Check row order and targets.
The internal early-stopping splits of the native wrappers still apply.
Also fit one separate LightGBM pipeline at num_leaves=15 (within 2–256).
Eight Pipeline.fit calls per task if complete, plus one cross-fitted
head. No models are chosen using outer outcomes.

* A selects a default booster by pooled TRAIN out-of-fold (OOF) AUC or
  logloss. Its probabilities come from the corresponding native branch.
* B adds only the fixed leaf alternative to A. This is a bounded probe,
  not a claim about the best possible tuned model.
* C is the native full-TRAIN logit stack. D clones its logit settings,
  fits on OOF probabilities and predicts from the very same full-TRAIN
  branches as C. D is the sole primary prediction returned to AMLB.
* Secondary D_bag uses D's head on the average of three fold models'
  output matrices. D_weighted greedily adds ten members with replacement
  from the three base families using OOF performance. Break ties by
  individual OOF performance then fixed order. Apply these weights to
  bagged probabilities. Report all four individual models separately.

Seal all predictions before the experiment reads test targets. The
AMLB parent still transports those labels for scoring. Require identical
OOF partitions, one prediction per TRAIN row, finite normalized outputs,
reconstructed native and OOF probabilities and agreement with the AMLB
primary metric within 1e-5. Independent post-run audit checks frozen
hashes first. Report failures separately, without imputed scores.
For D versus C require mean paired AUC gain ≥0.001 on binary tasks and
geometric mean logloss ratio ≤0.99 on multiclass tasks, with more wins
than losses in each cohort and ≥80% overall coverage. Treat ties within
1e-8 as equal. Compare other arms descriptively. Include existing valid
H43 baseline fold 0 and unambiguous AutoGluon_benchmark and lightautoml
2023Q2 public 1h8c_gp3 records on matching task IDs and fold only.
Public results used different hardware and versions. One fold per task,
historical exploration and a finite menu cannot establish an oracle
ceiling or justify default changes.

One sequential worker per host, eight threads, 324 s per pipeline fit,
3240 s for the shared experiment including prediction and evidence.
AMLB duration and training duration each ≤3600 s. Prediction is charged
inside training and reported separately as zero, so no inference timing
claim. H43 queue guard 3900 s plus five seconds termination grace,
exclusive directories, host lock, stop after three infrastructure errors.
No overlap or repeat of started jobs. All arms share compute in one job.

Local preflight 3 passed and 2 host-only skips. Each host passed 5 tests
including binary and multiclass synthetic fits and corruption detection,
plus actual AMLB parent/caller/callee synthetic transport and prediction.
V1 selection test exposed a greedily included weak member under tied
binary AUC. The individual-score tie break was fixed before admission.
All preflight files retained. No real H59 task fitted before freeze.

### H59 launch and first read-only checks · 2026-12-20 Moscow

Prospective commit 11781a884af9d7e0601682a914e2b0ed114894bd. New sibling
stack-capacity-20261220 on each host. Each 1506-entry manifest verified
before launch. All timestamps below are UTC on December 19.

| Host | Start | Queue PID | Manifest SHA256 |
| --- | --- | ---: | --- |
| Ruthenium | 23:04:36 | 50107 | a2c90528913b3d5646b1b4c1954c91f62c3acca6b7a2d843cd9378fc81e30e0f |
| Copper | 23:04:39 | 1346953 | ab6cacd151f0f415041f20e7425e91722e34a9035ccbde3044b8756e0ddfea38 |
| Dysprosium | 23:04:36 | 32482 | 97ae6d97e720ffdeae6aabf73d345c9c4d1c65b5d89bb6638c7978392ef176dd |

Each queue owns 13 jobs. At 23:07:18 seven completed, zero failed,
three in progress. Manifest verification and separate read-only
run_stack_capacity.py audit reconstructed six completed jobs through
Australian, blood-transfusion, cnae-9, car, credit-g and jasmine.
The seventh completed after this check. No selection from partial scores.
Keep frozen sources intact. Do not retry started tasks.

The terminal summary helper expects all three complete host audit JSONs
in the order above. It rejects missing tasks and handles explicit failures
separately. Local tests 4 passed, 2 host-only skips. Historical references
available before intersection with successful H59 jobs comprise 38 H43
baseline, 11 AutoGluon and 10 LightAutoML scores. The public file SHA256
matches the pinned 2023Q2 analysis. No matching by dataset name alone.

### H59 final audit · 2026-12-20

All 39 fold-zero jobs terminated once. Ruthenium, Copper and Dysprosium
finished at 00:18:02, 00:26:09 and 00:13:20 UTC respectively, with no
remaining queue or training processes. Each 1506-entry manifest verified
before separate read-only reconstruction. 38 valid jobs (97.4%). Dionis
timed out in the first inner native Pipeline.fit at its 324 s limit.
The wrapper returned zero after 383.84 s with a missing result. No score
imputed or retry. Median valid AMLB duration 103.15 s, maximum 1887.8 s
for the shared experiment. This does not isolate any arm's training cost.

The primary D versus C gate passed. The inputs to both final logistic
heads at inference were identical. Only D trained its head on cross-fitted
predictions. All counts below refer to external fold 0, with ties at 1e-8.
Binary effect is mean AUC difference. Multiclass effect is geometric
mean of paired logloss ratios minus one. Positive AUC and negative loss
changes favor the first arm.

| Comparison | Binary wins/ties/losses | AUC change | Multiclass wins/ties/losses | Logloss change |
| --- | ---: | ---: | ---: | ---: |
| D vs C | 18/1/3 | +0.004658 | 13/0/3 | −4.66% |
| B vs A | 0/20/2 | −0.000071 | 1/15/0 | −0.15% |
| C vs B | 10/0/12 | −0.001762 | 2/0/14 | +37.62% |
| D_bag vs D | 7/0/15 | +0.001023 | 4/0/12 | +8.03% |
| D_weighted vs D | 9/0/13 | +0.001707 | 11/0/5 | −0.96% |
| D vs historical H43 baseline | 9/0/12 | −0.004880 | 8/0/8 | +0.25% |

Descriptive D versus A check after the main analysis. D beat the single
TRAIN-selected booster on 18/22 binary tasks (mean AUC +0.002826) and
5/16 multiclass tasks (median relative loss +2.38%). The geometric
multiclass ratio was 1.3100, sensitive to Shuttle (D 0.0005490, A
0.0000164). Excluding Shuttle for sensitivity gives 1.0555. All tasks
remain in the primary result. No per-task winner selected on outer labels.

On fabert, C/D loss was 0.89771/0.75469 versus H43 1.03313. On vehicle
it was 0.47004/0.41589 versus 0.30625. Covertype remained at 0.32686
for D versus 0.05835 for public AutoGluon and 0.08168 for LightAutoML.
D won 1/10 and 2/10 comparisons with those historical systems respectively
on seven binary and three multiclass tasks. Hardware, software versions,
coverage and a single fold limit those comparisons. The tested menu shows
a benefit from cross-fitting this fixed graph, without establishing a
general improvement over searched FEDOT or a quality ceiling.

[Summary](h59-summary.json) includes all arm comparisons and task scores.
Binary values in the JSON are **1 − AUC**. [Ruthenium](h59-ruthenium.json),
[Copper](h59-copper.json) and [Dysprosium](h59-dysprosium.json) include
individual models and the separate TRAIN selection records.
[Export verification](h59-exports.json) matched all 38 exported prediction
matrices to D (maximum absolute difference 1.11e-16), classes and truth.
All 37 valid H43 pairs matched row counts and ordered label digests.
Guillermo lacks H43 and Dionis lacks H59. Digests do not distinguish
permutations within a class. No runtime, default or optimizer change.

## H60 · single-model capacity · prospective 2026-12-20

New branch codex/amlb-single-model-capacity from fd2e49f6. Leave evolution
paused. The H59 TRAIN records for each of the three base families showed
higher pooled out-of-fold (OOF) error than error on full training inputs
on all 38 successful tasks. Median gaps in 1 − AUC were 0.03760, 0.03937
and 0.05174 for CatBoost, LightGBM and XGBoost. Median logloss gaps were
0.08203, 0.10842 and 0.14726. Different train sizes and internal validation
also affect those gaps. They motivate testing stronger leaf regularization
without assuming a cause or using outer scores for settings.

Run [39 paired diagnostics](h60-single-capacity-plan.json), one AMLB job
per task, OpenML fold 1, same assignment as H59, seed 104730. No repeat
of H59 fold 0 or H43 evolution. Fold 1 was evaluated historically and its
rows overlap the explored TRAIN partitions. This is a bounded test of
attainable single-model performance, without an independent data claim.

Each job uses separate one-node FEDOT pipelines. For each family compare
its native parameters with exactly one intervention, L2 penalty 3. Use
CatBoost l2_leaf_reg, LightGBM reg_lambda and XGBoost lambda in the
existing search domains. Native values are 0.01, 0 and 1 respectively.
Penalty scales differ across implementations. No new tree limits, feature
changes, new model types, stacks, ensembles or adaptive proposal lists.

1. For each of three stratified TRAIN folds (split seed 42), fit all six
   configurations. Select one default from three and one model from all
   six by pooled OOF AUC or logloss. Resolve ties by fixed family order
   with defaults first. Save the choice before predicting external rows.
2. Fit each of the six on full TRAIN with native internal validation.
   Return only the selected single model's probabilities to AMLB. Report
   each paired family comparison separately. Never choose by outer score.
3. Separately refit that chosen configuration once using all TRAIN rows
   without validation, for the rounded mean of its three inner prediction
   horizons. Count XGBoost best_iteration + 1 when present. Check actual
   training row counts and retained rounds. Flag a short refit, keep its
   realized result and avoid attributing it to the exact requested horizon.
4. Separately assess temperature calibration of the selected native output
   using a single slope fitted to multiclass TRAIN OOF log probabilities
   in [0.5, 2]. Keep identity if no internal improvement. Binary predictions
   stay unchanged. No combination with the all-row refit.

The primary gate for six-way versus three-way selection across at least 32
complete tasks requires mean paired binary AUC gain ≥0.001 and geometric mean
multiclass logloss ratio ≤0.99, with more wins than losses in each cohort
(absolute tie tolerance 1e-8). All other comparisons are descriptive.
Validate OOF row coverage, reported training and validation sizes, L2
from fitted model parameters, class order, probability normalization,
selection, exported probabilities and AMLB scores. Use valid fold 1 H43
baseline references only with matching class and ordered target digests.
Public 2023Q2 1h8c_gp3 comparisons use exact task IDs and fold, excluding
duplicates or missing scores. Different hardware and software apply.

Up to 25 Pipeline.fit calls per job, one worker per host, eight threads,
324 s per fit capped by remaining time, 3240 s for shared computation
including prediction and evidence, 3600 s AMLB duration and training
duration. No inference-time claim. Frozen H43 queue guard 3900 s plus
five seconds termination grace. Failures stay explicit. No retries,
expansion, shared changes or default promotion. Retain all artifacts.

Local preflight 4 passed, 2 host-only skips. Each host passed 5 tests
with binary and multiclass synthetic data, corruption detection and
separate all-row checks. Each also passed actual AMLB parent/caller/callee
synthetic transport and a separate read-only audit. Preflight inputs and
outputs retained. No actual H60 task was run before the prospective push.

### H60 launch · 2026-12-20

Prospective commit c548ff111a560175a994d56bc2845596d038badb pushed
before launch. New isolated single-capacity-20261220 on each host.
All three inherited 1506-entry H59 manifests checked before copying.
Each new 1510-entry manifest checked before launch. The child exec.py
is a diagnostic copy of single_capacity.py with the frozen H59 helpers.
The H59 runtime sources, vendor and experiment artifacts remain untouched.
The H43 queue provides exclusive directories, locking and timing guards.

| Host | Start UTC | Queue PID | Manifest SHA256 |
| --- | --- | ---: | --- |
| Ruthenium | 19:24:35 | 65513 | 09336bfbe28c9dd03a20cfcb42ebfefc3777fee61b52e4aa630393ac8692ec34 |
| Copper | 19:24:38 | 1664655 | e2249b7747fbcc19cd15f60d860bfa2a7de641937b16e1a7d7388a534f405116 |
| Dysprosium | 19:24:34 | 47709 | 06bd305043045a8636a441f8c4011820c4dbca78e74f78a5142423183dcc4f52 |

Confirmed live benchmark parents and real framework children on all three
hosts with isolated paths and no operation defaults overlay. Each queue
owns 13 tasks. Before any terminal comparison check the manifest pin and
file hashes, then run the separate read-only run_single_capacity.py audit.
Use summarize_single_capacity.py with host audits in plan order. Before
intersection with completed H60 jobs, valid historical fold 1 references
cover 37 H43, 11 AutoGluon and 10 LightAutoML scores.

At 19:25:54 UTC four jobs completed, zero failed, three active.
The first independent checks covered Australian, blood-transfusion and
car. Each had 25 fits, reconstructed OOF selection and matching AMLB
exports. All-row fits used 621/673/1555 rows with no evaluation subset
and reached the selected 106/11/62 rounds, respectively. No decision
based on partial external scores. No reuse of started jobs.

### H60 final audit · 2026-12-21

**The primary hypothesis failed.** Selecting among six single models by
TRAIN OOF score instead of three defaults cleared the binary criterion
and missed both multiclass criteria. The selector chose L2 = 3 on 20/22
binary and 4/14 multiclass tasks. Of the four changed multiclass choices,
one improved on the external fold. Keep the existing defaults.

All 39 jobs terminated on 2026-12-20 UTC. The separate read-only audits
followed verification of each pinned manifest and all 1510 entries per
host. No workers remained. [Ruthenium](h60-ruthenium.json) finished at
22:05:20 with 12 valid jobs, [Copper](h60-copper.json) at 22:04:10 with
13 and [Dysprosium](h60-dysprosium.json) at 21:48:18 with 11. The audits
reconstructed TRAIN splits, OOF selection, fit sizes and penalties,
round counts, calibration, class order, exported predictions and scores.
The frozen summarizer reproduced the [paired results and per-task
scores](h60-summary.json) exactly. Local diagnostic tests passed 4 with
2 host-only skips.

The 36 valid tasks (92.31%) completed 900 fits. AMLB duration had median
159.65 s and maximum 3022.3 s for the entire diagnostic per task. Three
invalid jobs left another 32 completed fit records. All three benchmark
parents exited zero. No score was imputed and no job was repeated.

- Fashion-MNIST completed 18 inner fits. The first full TRAIN CatBoost
  fit timed out with 131 s allocated from the remaining budget. The child
  subsequently exited 139. The cause of that exit code remains unresolved.
- Robert completed 13 inner fits and exhausted the shared 3240 s budget.
- Dionis completed one CatBoost fit. The next LightGBM fit hit 324 s.

Each comparison counts wins, ties and losses for the first arm at the
frozen 1e-8 tolerance. Binary values in the JSON are 1 − AUC. The table
reports mean AUC gain (higher is better) and the geometric mean of paired
logloss ratios minus one (lower is better). Only the first row determines
the primary decision. The refit and temperature arms independently modify
the six-way selection. Binary calibration is the identity by design.

| Comparison | Binary W/T/L | Δ AUC | Multiclass W/T/L | Δ logloss |
| --- | ---: | ---: | ---: | ---: |
| Six choices vs three defaults | 14/2/6 | +0.004252 | 1/10/3 | +3.87% |
| All-row refit vs selected | 13/1/8 | −0.000552 | 11/0/3 | +0.37% |
| Temperature vs selected | 0/22/0 | 0 | 12/0/2 | −3.99% |
| CatBoost L2 = 3 vs native | 14/0/8 | +0.002841 | 1/0/13 | +12.80% |
| LightGBM L2 = 3 vs native | 12/0/10 | +0.000605 | 4/0/10 | +5.35% |
| XGBoost L2 = 3 vs native | 14/0/8 | +0.001004 | 7/0/7 | +8.63% |
| Selected vs historical H43 baseline | 6/0/14 | +0.001000 | 5/1/8 | −5.64% |
| Temperature vs historical H43 baseline | 6/0/14 | +0.001000 | 9/0/5 | −9.40% |

**Temperature calibration** gave the most consistent secondary multiclass
result. Median relative logloss change was −1.31%. In a post hoc sensitivity
check, dropping any one task left the geometric change between −4.41% and
−2.56%. The all-row refit had median change −2.51% but was sensitive to
Shuttle (0.0003573 to 0.0010119). Excluding Shuttle would give −7.33%.
The reported result includes it and the short Helena refit (981 of 1786
requested rounds). The other 35 refits reached their target.

All 34 H43 pairs matched class and ordered target digests. The binary
gain over H43 before rounding was +0.00099964, with losses on 14 of 20
tasks. For each public AMLB 2023Q2 1h8c_gp3 reference, exact task and fold
matching left seven binary and three multiclass tasks. Both the selected
and the calibrated arm beat AutoGluon benchmark once in ten pairs and
LightAutoML once in ten. On fabert, calibration reduced logloss from
0.85307 to 0.83805, versus 1.12935 for H43, 0.66598 for AutoGluon and
0.75102 for LightAutoML. On Covertype the corresponding H60 change was
0.32883 to 0.31178, versus 0.05870 and 0.08150 for the public frameworks.

Hardware and versions differ across historical runs. The small public
intersection limits generalization. H60 measures attainable results for a
fixed menu on one previously explored fold. It cannot establish a global
single-model ceiling or isolate optimizer effects. H59 used fold 0.
External scores were used only for reporting. No changes to the runtime,
defaults or search policy followed this audit.

## H61 · LightGBM row sampling and split thresholds · prospective 2026-12-21

Review of the pinned upstream implementations identified two distinct
sources of randomness in one booster. The H59 TRAIN gaps motivate testing
regularization inside trees. The H60 TRAIN logs show the same native
bagging fraction of 0.85 and no frequency in the graph. The FEDOT
LightGBM implementation forwards the parameters. Its tuning space varies
the fraction and subsample, with neither frequency alias in the space.
LightGBM needs a positive frequency to activate row sampling.

- [LightAutoML BoostLGBM](https://github.com/sb-ai-lab/LightAutoML/blob/2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a/lightautoml/ml_algo/boost_lgbm.py)
  sets bagging_freq=1 with fraction 0.7. Its classification initialization
  adjusts leaves, learning rate and patience with row count. Transfer
  only the frequency to isolate the effect of FEDOT's existing fraction.
- [AutoGluon default GBM portfolio](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/configs/hyperparameter_configs.py)
  includes XT alongside standard GBM and Large. XT randomizes the
  threshold considered per feature. Transfer only extra_trees=True.
  Large also changes leaves, minimum leaf size, feature fraction and rate.
- The inspected AutoGluon baseline parameters use rates 0.05 for GBM
  and CatBoost and 0.1 for XGBoost. LightAutoML's CatBoost base parameters
  already share depth 5, max_bin 32, rate 0.03 and L2 0.01 with FEDOT.
  Its XGBoost base uses 3000 rounds and patience 100. No foreign training
  budgets, feature pipelines or model ensembles are imported.

[Fixed plan](h61-split-sampling-plan.json) on all 39 tasks, OpenML fold 2,
seed 104731. Four separate one-node FEDOT fits per job in fixed order.
The native control uses the standard graph. Rows adds bagging_freq=1.
XT adds extra_trees=True. Both applies these two settings together.
Return the rows arm to AMLB unconditionally. No optimizer, candidate
selection, calibration or refit. This previously explored fold permits
paired measurements only. No H59/H60 cross-fold comparison or external
label feedback. No claim about the full upstream frameworks.

Keep native 100 rounds, internal validation and patience 30. One job at
a time per host, 8 threads, 324 s fit allowance bounded by remaining
3240 s computation, 3600 s AMLB training and duration limits. H43 queue
guard 3900 s plus 5 s termination grace. Preserve partial evidence and
failures. No retries, extra proposals, changed limits or default changes.

Audit each host manifest before independent scoring. Compare ordered
feature/label fingerprints for actual train and validation inputs of
all four arms. Parse canonical parameters and internal root counts
from the serialized first five retained boosting iterations or fewer.
Require identical remaining native parameters, 8 threads and full
root counts for observed splits in native and XT. Count a task as
informative if all four arms show splits and both sampled arms have at
least one reduced root. Require at least 32 informative tasks and
median across tasks of within-task median root fractions in [0.80, 0.90]
for each sampled arm. Keep all valid jobs for quality even if sampling
is inconclusive. Check row order, normalized probabilities, classes,
AMLB exports, scores, budgets and status. Reuse H59 paired statistics.

The primary test compares rows against native. Require the mechanism
check above, binary mean AUC gain ≥0.001, multiclass geometric logloss
ratio ≤0.99 and more wins than losses in each cohort (tie tolerance
1e-8). XT vs native and both vs each other arm are descriptive.
Use no partial scores to select configurations.

Local tests passed 4 with 2 host-only skips. Each host passed 5 tests
including actual binary and multiclass fits and rejecting corrupt row
indices. Each passed real synthetic AMLB transport. Shell quoting broke
the first independent audit command before reading the evidence. The
corrected command audited the retained data without rerunning training.
All three hosts showed 72 fit and 18 validation rows, full root counts
in native and XT, and 62 or 63 rows in observed sampled roots. All
preflight files retained. No H61 benchmark task has run yet.

### H61 launch · 2026-12-21

Pushed 0021d357728e61e53bf636ac4c3dbd24aef1244b before launch.
Each isolated split-sampling-20261221 copy inherited verified H60
files, keeping the previous child in preflight/h60-exec.py. Checked
1513 manifest entries per host including the new diagnostic child.
Protocol SHA256 af8eb3e33cec0b94c45d00e638e17da75a1a97d64bd223214a417292400e34ba.

| Host | Start UTC | Queue PID | Manifest SHA256 |
| --- | --- | ---: | --- |
| Ruthenium | 12:27:54 | 80913 | 0ed2fa5fedb116afac606d6734626a3f84e6c6f2d9f4f432b635c3424e68d961 |
| Copper | 12:27:56 | 1932339 | deb08a9a6b0cde08606bbb1eed5b39e2c18df01949dd5f7088cf56e811b913fb |
| Dysprosium | 12:27:53 | 63709 | 1e1be44a3a6a6e1ee67b65ebd666a9c34e7c83f2ae794b2aebb3e09ada522107 |

Confirmed real parents and framework children with isolated imports and
no operation defaults overlay. Ten terminal successes, zero failures at
12:31:16 UTC. Separate manifest-first audits checked Australian,
blood-transfusion, car, credit-g and jasmine. Native and XT roots used
all fit rows. For example, on Australian the first three sampled roots
used 425, 420 and 415 of 496 fit rows. No partial score interpretation.

## H62 · cross-dataset transfer of single-model configurations · prospective

The pinned [AutoGluon zero-shot portfolio](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/configs/zeroshot/zeroshot_portfolio_2023.py)
includes TabRepo-derived configurations alongside defaults, e.g. CatBoost
r177 with depth 6, L2 ≈2.154 and rate ≈0.06864. Adapt the cross-dataset
principle to a fixed FEDOT menu. The exact ranking rule below is ours.
H60 TRAIN OOF choices of L2 differed between binary and multiclass tasks.
Test whether experience on other tasks improves coverage at three slots.

Use only metric type and choice.scores for 36 valid tasks from the pinned
H60 audits. Leave each task out entirely when forming its menu. Within
its metric cohort enumerate the 20 triples of the existing six settings.
Minimize the sum across other tasks of the number of configurations
strictly better than each triple's best. Resolve ties by H60 order.
On the excluded task compare the best OOF error within this triple
against the best among the three native families. Count matches to the
six-way minimum within 1e-8 as descriptive coverage. Require mean binary
AUC gain ≥0.001 and geometric multiclass logloss ratio ≤0.99 with more
wins than losses in each cohort. Verify menus and scores independently.

One local process, 30 s bound, no fitting, no remote work or H61 data.
Three synthetic tests passed, including target exclusion and external
score isolation. OOF minima quantify attainable TRAIN evidence only.
Selection on these same scores is optimistic. The task collection has
been explored. No claim about deployment quality, timing or generalization.

### H62 TRAIN audit and frozen reporting choices · 2026-12-21

Pushed acc58aeebdf54fb64b65f0510a71a0da638a5ba0 before the replay.
Verified code against that commit. The replay took 0.078 s locally and
made no fits. [Frozen choices](h62-transfer-train.json) SHA256
a85db99d1d18711eb0459842aa5dc47df5e9c8e56a5f17c6b6cd7156080d361a.
An independent calculation with sorted per-task ranks and a second
enumeration verified every menu, selected arm, TRAIN metric and count.

The TRAIN criterion passed in both cohorts. In binary classification
the transferred menu improved mean OOF AUC by 0.003971 (18 wins, 2 ties,
2 losses), matching the six-way optimum on 18/22 tasks versus 2/22 for
defaults. Twenty menus took all three L2 variants. Two kept standard
LightGBM with the L2 variants of CatBoost and XGBoost. For multiclass
all 14 menus contained native CatBoost, native XGBoost and CatBoost
with L2 = 3. Geometric OOF logloss change was −1.26% (3 wins, 11 ties,
0 losses). The median change was zero. Coverage was 13/14 versus 10/14.

Before looking up historical external scores, freeze all 36 choices.
Report transfer vs the three defaults and vs the six-way selector on
the same H60 fold 1 using only those recorded choices. H60 external
results have already been explored. This lookup is descriptive only,
with no gate, model fitting, reranking or downstream adaptive use.
One local process, 30 s bound. The synthetic reporting test confirms
that a worse frozen choice remains selected and missing tasks fail.

### H62 descriptive external audit · 2026-12-21

Pushed 826096d3c7575462b6b6f39b061710d637a79171 before the lookup.
Verified the reporting script and frozen TRAIN choices against this
commit. The local process took 0.062 s. Independently checked every
lookup against h60-summary.json and recomputed paired means, geometric
ratios and win/tie/loss counts. [External lookup](h62-transfer-outer.json)
SHA256 9c8a7d8c02b5896b155263a698479c05db3712071d3826d71f7a4157703d3a92.

| Historical comparison | Binary W/T/L | Δ AUC | Multiclass W/T/L | Δ logloss |
| --- | ---: | ---: | ---: | ---: |
| Transferred three vs three defaults | 13/2/7 | +0.003567 | 1/11/2 | +3.53% |
| Transferred three vs six choices | 1/18/3 | −0.000685 | 1/13/0 | −0.33% |

The binary improvement over defaults persisted on this archived fold.
The multiclass improvement observed internally reversed, with only
three changed scores. The same external score as the six-way selector
occurred on 31/36 tasks. This measures a restricted menu and uses
previously explored records. It establishes neither a quality ceiling
nor a measured runtime saving. No further settings were chosen from
these scores. Combined local checks for H61 and H62 passed 8 with
2 host-only skips.

### H61 progress · 2026-12-21 12:35 UTC

All three queues remain active, 22 jobs have valid terminal markers and
none has failed. Separate manifest-first checks now cover 21 completed
jobs (6 Ruthenium, 6 Copper, 9 Dysprosium) including verified splits,
model parameters, root counts, probabilities and exports. On fabert the
first root used 5930 rows in native and XT and 5021 in rows and both.
Final quality comparison awaits all terminal results. Do not start any
of the queued jobs separately.

### H61 final audit · 2026-12-21

**Enabling row sampling passed both predeclared quality criteria.**
With bagging_fraction fixed at 0.85, adding bagging_freq=1 improved
mean binary AUC by 0.002125 and reduced geometric mean multiclass
logloss by 3.82%. It won on 22 of 38 tasks. Improvements varied
substantially. Keep this finding specific to the one-node LightGBM
comparison on OpenML fold 2.

All three queues finished on 2026-12-21 UTC. [Ruthenium](h61-ruthenium.json)
finished at 12:53:27 with 13 valid tasks, [Copper](h61-copper.json) at
12:56:13 with 13 and [Dysprosium](h61-dysprosium.json) at 12:55:47 with 12.
No queue or benchmark workers remained at 15:20 UTC. Each separate
read-only audit first verified the host manifest pin and all 1513 files.
It checked actual train and validation fingerprints across arms, canonical
parameters, retained rounds, class and row order, probabilities, exports
and the AMLB result for the fixed rows arm. All 152 complete fit records
had a 324 s allowance and recorded less elapsed time than that allowance.
Median AMLB duration was 48.95 s, maximum 752.4 s for the four-arm job.

Dionis hit the 324 s pipeline timeout during the first (native) arm.
Only train.npy was saved in evidence. The benchmark parent exited zero
after 352.594 s, but AMLB reported NoResultError. No paired score,
imputation, or retry. All other tasks had informative splits. Across
tasks the median of within-task median root fractions was 100% in
native and XT and 84.9791% in rows and both, based on the first five
retained iterations or fewer. The mechanism criterion passed.

[Paired results](h61-summary.json) use mean AUC differences and geometric
mean logloss ratios minus one. Positive AUC and negative logloss changes
favor the first arm. The first comparison was primary. Independently
recomputed all five contrasts and root fractions from the host audits.

| Comparison | Binary W/T/L | Δ AUC | Multiclass W/T/L | Δ logloss |
| --- | ---: | ---: | ---: | ---: |
| Rows vs native | 12/0/10 | +0.002125 | 10/0/6 | −3.82% |
| XT vs native | 8/0/14 | +0.003125 | 8/0/8 | +21.49% |
| Both vs native | 8/0/14 | +0.001606 | 7/0/9 | +25.14% |
| Both vs XT | 8/0/14 | −0.001519 | 3/0/13 | +3.00% |
| Both vs rows | 7/0/15 | −0.000518 | 5/0/11 | +30.11% |

Post hoc sensitivity checks show smaller median changes for rows
(+0.000187 AUC and −0.19% logloss). Omitting one task at a time
left mean AUC gains between 0.001160 and 0.002663 and logloss ratios
between 0.955833 and 0.989989. Shuttle contributed strongly because
its native logloss was only 0.0002335, falling to 0.0001455 with
sampling. Excluding Shuttle left about a 1.00% reduction. XT alone
raised logloss on Shuttle to 0.003371 and still increased geometric
mean logloss by 3.01% when Shuttle was excluded. All tasks remain in
the reported comparisons. No default changes, feature changes, or
adaptive use of external scores.

## H63 and H64 · size-dependent LightGBM complexity · prospective 2026-12-21

After verifying all three H61 manifests, inspect native TRAIN trees only.
Of 38 successful tasks, 14 had at most 5000 TRAIN rows. In five of these
(Australian, blood-transfusion, cnae-9, credit-g, vehicle) no tree in the
saved first five iterations reached 31 leaves. All 24 larger tasks had
at least one such tree. That establishes applicability for a size rule
and suggests a second constraint on small tasks. No external scores
inform these choices.

**H63.** Transfer the classification num_leaves schedule from
[LightAutoML BoostLGBM](https://github.com/sb-ai-lab/LightAutoML/blob/2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a/lightautoml/ml_algo/boost_lgbm.py).
Use total outer TRAIN size before the internal validation split, following
the upstream use of iterator.train. Preserve the nonmonotone middle step.
Compare to native LightGBM (31 leaves) within each job.

| TRAIN rows | ≤5000 | 5001–10000 | 10001–20000 | 20001–50000 | 50001–100000 | 100001–300000 | >300000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Leaves | 16 | 32 | 64 | 32 | 64 | 128 | 244 |

**H64.** For at most 5000 TRAIN rows also run the two matched variants
with min_data_in_leaf=3 from [AutoGluon GBM Large](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/configs/hyperparameter_configs.py).
Only this parameter changes from 20. Compare the minimum at 31 and
16 leaves, and the leaf limit at minimum 3. Report changes in realized
maximum leaves and quality separately. LightGBM approximates this
minimum through Hessians, so individual leaves may contain fewer rows.
This small-sample analysis is descriptive.

[Plan](h63-leaf-schedule-plan.json) on the same 39 AMLB tasks, fold 3,
seed 104732. One job per task. Fit separate single nodes in order
native, schedule, then minimum and joint if small. Always export
schedule. No optimizer, tuning, stacking, calibration, refit, extra
proposals or default changes. Keep native learning rate 0.1, 100 rounds,
patience 30, bagging_freq=0, extra_trees off and native Hessian rules.
Each host runs one worker at a time with eight threads. Per-fit cap 324 s
bounded by remaining 3240 s computation, AMLB training and duration
limits 3600 s. H43 queue guard 3900 s plus five seconds termination grace.
No retries or extensions. The fold has been explored historically.

Verify manifests, actual split fingerprints and canonical parameters,
all retained trees in compressed LightGBM text, per-tree row counts,
class order, internal validation curves, normalized probabilities,
AMLB exports, scores and budgets. Require at least 32 complete tasks.
At least eight small tasks must reduce median leaves and at least eight
tasks assigned 64 or more must actually exceed 31 leaves. H63 quality
requires mean AUC gain ≥0.001 and geometric multiclass logloss ratio
≤0.99, with more wins than losses in both cohorts (1e-8 tolerance).
All valid pairs count, including tasks whose realized complexity
barely changes. Report strata by scheduled leaf limit separately.

Local preflight passed 9 with 3 host-only skips. All three hosts passed
11 tests each, including actual binary, multiclass, categorical and
10002-row fixtures, corruption rejection and all interval boundaries.
Each also passed synthetic AMLB transport and separate read-only audit.
Retain all preflight evidence. No H63 or H64 main task has run yet.

### H63/H64 launch · 2026-12-21

Pushed 5be73906843f0c1118e1735db5cb821f3821dbc2 before launch.
New isolated leaf-schedule-20261221 copies on all three hosts. Checked
each previous 1513-entry manifest before copying and each new 1516-entry
manifest before launch. The old diagnostic child is retained separately
under preflight. Protocol SHA256
7d1b58b6afb57e5cba3f0d0906571cc29541ca2da89d3cf6548c63581c50b547.

| Host | Start UTC | Queue PID | Manifest SHA256 |
| --- | --- | ---: | --- |
| Ruthenium | 16:00:05 | 86514 | 94e761a225c976af6d4b3fd5eb21994cd71bde174e254160f9340cc18e6d7f4a |
| Copper | 16:00:07 | 1990214 | b1ffbd2efbd33409757a055159ab8fb9467d39b453e664daef0c3309a64e98a0 |
| Dysprosium | 16:00:04 | 69811 | 1df724e1f82a533b0d60eeaa0cb6b9bebaa6bcd12719b5d45ebfb4beac9f2fc9 |

Confirmed isolated parents and actual framework children without defaults
overlays. Seven completed jobs and zero failures at 16:02:17 UTC.
Independent audits for Australian, blood-transfusion, car and credit-g
verified all four configurations. Their native median leaves were 20,
19.5, 27 and 28 respectively. The size rule produced 16 in each case,
minimum alone 31 and joint 16. No partial score interpretation.

## H65 · early choice of tree complexity · prospective 2026-12-21

The first TRAIN tree checks confirm that the candidate and control can
realize different structures. Test whether a short validation prefix can
identify the appropriate leaf limit before paying for both full curves.
AutoGluon's LightGBM wrapper records learning curves and supports adaptive
patience. The two-arm choice and 25-round cutoff here are our diagnostic.

Use only H63 native and schedule validation logs on completed jobs after
all queues finish. Exclude failed jobs explicitly. For each task take
the lower minimum internal logloss through round 25, breaking exact ties
toward native. Compare the selected arm's full recorded validation
minimum to the better of the two full recorded minima. Check at least
32 pairs, at least 80% within 1% of the better minimum, geometric ratio
≤1.01, and at least 20% aggregate rounds saved versus paying for both.
Charge all evaluated rounds including patience on the selected arm,
plus the other arm's first 25. Reject short or invalid curves. Report
exact agreement and round counts. No fitting, warm start or new outer
prediction. Same-validation minima are optimistic and binary logloss
does not measure AUC. This is a feasibility test, with no speed or
generalization claim. Rounds have unequal costs across settings.

Read-only extraction from verified artifacts, one local replay with a
30 s bound. No changes to started stages. Five local synthetic tests
passed, including a late reversal invisible to the prefix selector.

## H66 · minimum leaf Hessian on small multiclass tasks · prospective 2026-12-21

H63/H64 TRAIN trees on mfeat-factors showed median two leaves for all
four settings. In an exploratory scan, 620 of 870 native trees below
31 leaves had total serialized leaf weight less than would be needed
for another leaf at minimum Hessian 1.0. This preliminary count included
any zero-weight constant-tree sentinels. H66 excludes one-leaf trees
from the mass check. Sufficient aggregate weight does not ensure a
valid split. The probe tests the suspected mechanism directly.

[LightAutoML](https://github.com/sb-ai-lab/LightAutoML/blob/2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a/lightautoml/ml_algo/boost_lgbm.py)
allows log-scale min_sum_hessian_in_leaf from 0.001 to 10 when estimated
trials exceed 30. Test one value, the logarithmic midpoint 0.1, through
the equivalent min_child_weight parameter. Keep all other native settings
including 31 leaves, minimum 20 rows, 100 rounds, validation, patience 30,
learning rate 0.1 and bagging off. The experimental 1.0 default originally
protected against unstable Newton updates with rare classes on Dionis.
No rule change for large tasks, including Dionis.

[Five fixed jobs](h66-leaf-weight-plan.json) cover every H63 small
multiclass task (at most 5000 TRAIN rows). Use vehicle, cnae-9, segment,
car and mfeat-factors with the same host, fold 3 and seed 104732 as H63.
Fit only the new candidate. Reuse its exact H63 native control from
the frozen evidence. Check actual split fingerprints, classes, targets,
canonical parameters except the intervention, all retained trees,
internal losses at retained rounds, external probabilities and exports.
Compare median leaves over the common prefix of retained rounds.
Report the fraction of sub-limit nonconstant trees whose Hessian sum
divided by the configured threshold plus 0.001 falls below the current
number of leaves plus one.

Require all five pairs, increased median leaves on mfeat-factors, at least
1% geometric improvement on internal validation logloss, more wins than
losses and no task with more than 2% internal degradation. The motivating
task is exploratory. The same validation set also controls stopping.
External logloss is descriptive only. No selection using external scores.

Use new leaf-weight-20261221 copies. Wait for the H63 queue to finish
before training on that host. One worker per host, eight threads, 324 s
per fit, 3240 s computation, 3600 s AMLB training and duration, 3900 s
guard plus five seconds termination grace. No retries, extra values or
default changes. Local tests passed 4 with 1 host-only skip. Require
host preflight and pinned files before launch.

### H66 launch · 2026-12-21

Pushed 232f26b328d90522af7f9f666aef5a7e49f1272e before launch.
Each host passed four tests, synthetic AMLB transport and a separate
weight and probability export check. Each new copy has 1520 verified
entries, including the protocol with SHA256
eac4ac525cc33596f60dee6d6cb0117c8d28243b200ac2b1424832f7538e7e4e.
Confirmed isolated parents and children without a defaults overlay.

| Host | Start UTC | Queue PID | Manifest SHA256 |
| --- | --- | ---: | --- |
| Ruthenium | 16:21:30 | 91171 | f39ff1fa3a29eea1b013d29e181e9f863277c01bd327180fbe89c33446b2b7ad |
| Copper | 16:23:37 | 2000056 | 1bddc67eae8e312b9c4b9de1b260f3448c244c17480bda9e9d0084378328eb0d |
| Dysprosium | 16:23:31 | 75020 | bdbaea44eca33cd46b8e95516fd1d0e74ea66044464d6d9d7c692031af241fcf |

## H63–H65 · audited results · 2026-12-21

All three queues finished at 16:17:51, 16:21:12 and 16:20:24 UTC in
the order above. Each independent audit verified the pinned 1516 entries.
Audits for [Ruthenium](h63-ruthenium.json), [Copper](h63-copper.json) and
[Dysprosium](h63-dysprosium.json) accompany the [summary](h63-summary.json).
38 of 39 jobs produced 104 completed models. Valid jobs had median
AMLB duration 36.25 s and maximum 430.4 s, including multiple fits.
Dionis failed on the first native fit at the 324 s pipeline limit.
Only train.npy survived in evidence. The parent returned code 0 after
355.04 s with NoResultError. No paired score, retry or imputation.

**H63 passed.** Rechecked splits, parameters, retained trees, validation
curves, class order, prediction files and budgets. The scheduled cap
reduced median leaves in 12 of 14 small tasks. All 15 valid tasks
assigned at least 64 leaves produced trees with more than 31 leaves.
On the explored outer fold the average AUC difference was +0.001231
(14 wins, 8 losses). Multiclass geometric mean logloss fell 6.38%
(10 wins, 6 losses). Medians were +0.000427 and −0.73%. All tasks
remain in the primary analysis. Omitting Covertype in a sensitivity
check leaves a 1.37% reduction. Omitting kc1 leaves +0.000844 AUC,
below the registered +0.001 cutoff. These checks show task sensitivity.

| Cap | Tasks | Median leaves before → after | Binary n | Δ AUC | Multiclass n | Δ logloss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 14 | 27.5 → 16 | 9 | −0.000060 | 5 | −1.85% |
| 32 | 9 | 31 → 32 | 5 | +0.001806 | 4 | −0.28% |
| 64 | 11 | 31 → 64 | 5 | +0.001886 | 6 | −1.69% |
| 128 | 1 | 31 → 128 | 1 | +0.001865 | 0 | — |
| 244 | 3 | 31 → 244 | 2 | +0.003651 | 1 | −57.22% |

**H64, descriptive.** Reducing the minimum from 20 to 3 increased
the realized maximum leaf count in five small tasks at cap 31.
Independent recalculation confirmed all three contrasts on 9 binary
and 5 multiclass tasks. A uniform reduction has weak support.

| Change | Binary W/T/L | Δ AUC | Multiclass W/T/L | Δ logloss |
| --- | ---: | ---: | ---: | ---: |
| Minimum 20 → 3 at 31 | 6/0/3 | −0.005356 | 3/0/2 | +1.51% |
| Minimum 20 → 3 at 16 | 3/1/5 | −0.004530 | 4/0/1 | +3.05% |
| Cap 31 → 16 at minimum 3 | 3/0/6 | +0.000766 | 3/0/2 | −0.35% |

**H65 passed on internal validation.** [Replay](h65-summary.json) from
[Ruthenium](h65-ruthenium.json), [Copper](h65-copper.json) and
[Dysprosium](h65-dysprosium.json) after manifest verification. The
25-round decision matched the full winner in 31/38 and came within
1% in 34/38. Geometric loss ratio to the better minimum was 1.003574.
The worst miss was kr-vs-kp (+8.23%). Checked the choices, minima
and costs separately. The replay charged 4224 of 6540 evaluated
rounds, saving 35.41% relative to completing both arms. No wall-time
estimate. No extra training or external predictions.

## H67 · incremental value of the second prefix · prospective 2026-12-21

H65 chose native in 11 cases. Its two-full-curve comparator does
not measure whether these switches justify probing an extra model.
Use the frozen H65 choices and internal curves only. Compare logloss
at the actually retained rounds against always using the size rule.
Require all 38, a geometric ratio ≤0.99 and more wins than losses
(1e-8 tolerance) to support extra exploration. Always-native is a
secondary comparison. Charge the chosen full curve including patience
and the other prefix against the single comparator's actual rounds.
Count losses over 2%. No new cutoff search, fits or external scores.
Same-validation evidence is exploratory. One local read-only evaluation
bounded at 30 s. Two synthetic tests passed. Script SHA256
e92322ab678f8988b095e55bb4e5acd4af33a34002b83da38ff091f7aeedd696.

## H66 and H67 · audited results · 2026-12-21

**H66 changed tree structure but failed the validation gate.**
All five new jobs finished successfully. Queues ended at 16:22:03 UTC
on [Ruthenium](h66-ruthenium.json), 16:25:07 on [Copper](h66-copper.json)
and 16:24:23 on [Dysprosium](h66-dysprosium.json). No workers remained.
Each separate audit verified 1520 new and 1516 control files. Verified
the same fit and validation fingerprints, labels, class order, parameters
except the threshold, retained trees, predictions and resource bounds.
AMLB duration ranged from 16.4 to 37.1 s. The [summary](h66-summary.json)
was checked against H63 native scores and H65 internal curves.

Median leaves over matching rounds rose on all five tasks. On
mfeat-factors the full native median was two over 99 rounds. Restricting
both to the first 48 rounds gave 10 versus 31. Among nonconstant
trees below the cap across all retained rounds, 308/558 native and
7/207 candidate trees lacked aggregate weight for another leaf.
The two denominators differ because the models stopped at different
rounds. For car, vehicle and cnae-9 the same mass check found zero
such trees in either model. Local split constraints can still bind.

| Task | Matched rounds | Median leaves 1.0 → 0.1 | Internal Δ logloss | Descriptive outer Δ logloss |
| --- | ---: | ---: | ---: | ---: |
| vehicle | 41 | 23 → 25 | −2.48% | −7.52% |
| cnae-9 | 35 | 14 → 20 | −6.97% | −9.74% |
| segment | 38 | 25 → 31 | +5.03% | −17.79% |
| car | 97 | 27 → 29 | −0.17% | −0.06% |
| mfeat-factors | 48 | 10 → 31 | +2.50% | −4.37% |

Internal validation showed 3 wins and 2 losses with a geometric change
of −0.50%, short of the required 1% reduction. Both losses exceeded
the 2% harm threshold. Outer logloss decreased on all five tasks
on the exploratory fold, with a geometric change of −8.09%.
This descriptive result does not override the decision.

**H67 failed the incremental value gate.** Committed 2638bb24 before
the [retained-round analysis](h67-summary.json). Verified its script
hash before execution. Independently reconstructed choices, rounds,
geometric ratios and counts from the frozen validation curves.
Against using the size rule directly, paying for the second prefix
won 6, tied 27 and lost 5 with one degradation over 2%. Geometric
validation logloss fell just 0.08% for 4224 versus 3264 evaluated
rounds (+29.41%). Against native, it won 25, tied 11 and lost 2,
reducing validation loss by 4.57% for 28.94% more rounds. The H65
finding concerns savings against completing both curves. H67 shows
little incremental benefit over committing to the size rule immediately.

The [comparison](h63-leaf-outcomes.html) separates the exploratory outer
fold from internal round accounting. The simplest supported candidate
is the size rule alone. These single-node experiments leave the search
algorithm, shared installation and FEDOT defaults unchanged. They
provide no estimate of full-optimizer gains or ten-fold stability.

## H68 and H69 · prospective 2026-12-21

**H68.** Do the TRAIN-size leaf rule and per-round row sampling
complement each other in one LightGBM node? The H61 sampling and H63
size screens used different folds. Complete a matched two-by-two
experiment on fold 3, seed 104732, using the [fixed plan](h68-leaf-sampling-plan.json).
Include all 38 tasks with valid H63 controls. Dionis has no control
after its timeout and will not be retried. Reuse the two recorded H63
arms on the original hosts. Add only the two missing cells, in order.

| Model | Leaf limit | bagging_freq | Evidence |
| --- | --- | ---: | --- |
| Native | 31 | 0 | Frozen H63 |
| Schedule | H63 TRAIN-size rule | 0 | Frozen H63 |
| Rows | 31 | 1 | New |
| Combined | H63 TRAIN-size rule | 1 | New, AMLB export |

Keep bagging_fraction 0.85, minimum 20, learning rate 0.1, 100 rounds
and patience 30. Check the original manifest, task and host mapping,
fit and validation fingerprints, all other canonical parameters, every
retained tree and row count, label order, external predictions, exports
and budgets. Require at least 32 complete tasks and mean sampled root
fractions between 0.83 and 0.87 for both new arms. Exclude constant
tree sentinels. Average per task before averaging across tasks.

Primary comparison adds sampling to the size rule. Require mean binary
AUC gain ≥0.001 and geometric multiclass logloss ratio ≤0.99 with
more wins than losses in each cohort (1e-8 tolerance). Require the
same against Rows to claim an advantage over both individual rules.
Report both new arms versus native, plus the interaction as the
sampling AUC gain under the schedule minus that under 31 leaves and
the corresponding ratio of geometric logloss ratios. All outer results
are exploratory on this previously studied fold. No optimizer or tuning.

**H69.** Can a single positive temperature correct confidence on
multiclass tasks while preserving the winning class? Adapt the
[AutoGluon log probability transform](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/core/src/autogluon/core/calibrate/temperature_scaling.py).
Use a bounded scalar minimization on [0.5, 2] with at most 50 iterations
and retain 1 if fitting does not improve logloss. This is our solver.
Record one additional probability prediction on the combined model's
actual validation set. Match its loss to the retained round. On that
set use two shuffled halves (seed 104869), fit each temperature on the
opposite half, pool predictions and compare to unscaled logloss.
Require at least 12 tasks, ≥1% geometric reduction and more wins than
losses. The validation data already influenced early stopping.
Separately fit one temperature on the entire internal validation set
and save its external probabilities for descriptive comparison only.
Never use outer labels for calibration or choices. No binary changes.

Run leaf-sampling-20261221 in new isolated copies. One worker per
host with eight threads. Charge both fits, calibration and exports to
3240 s computation, at most 324 s per pipeline, AMLB training and
duration ≤3600 s and outer guard 3900 s plus five seconds termination
grace. No new fits on control arms, retries, extensions or default
changes. Protocol SHA256
d2f9d62f87049e705b30be400a1e409967463134e76e2e5d3e7936a8cf68e0c9.

Local preflight passed four tests with three host-only skips. Each
server passed all seven tests including matched binary, multiclass
and categorical fixtures, a 10002-row fixture, corrupted fingerprint
rejection and both calibration directions. Each passed the synthetic
AMLB parent/child run and separate read-only audit. No main task yet.

### H68 and H69 launch · 2026-12-21

Pushed 10c409b9fe6ec7cbc78dee83c962051f75c56fea before main runs.
Each isolated stage inherited verified H63 files, retained the earlier
child separately under preflight and installed a new diagnostic child
within that stage. Verified all 1520 entries before each launch.
Confirmed parent and framework child paths and absence of overlays.

| Host | Tasks | UTC start | Queue PID | Manifest SHA256 |
| --- | ---: | --- | ---: | --- |
| Ruthenium | 13 | 20:58:44 | 94810 | fdb05a539f8cc0cac21d90f1445275fb2dd2e2e3579726ed085394c21191b900 |
| Copper | 13 | 20:58:53 | 2073468 | 5441f2815ad88d3d8b4dc881adc48a7550b9f36e6ec85f1c02ea74a1c5da84b3 |
| Dysprosium | 12 | 20:58:41 | 78414 | b6c7850f2b9af743584a5579225902e0009209dc45d2a9c413cd3b9235eb2538 |

The 38 tasks include 22 binary and 16 multiclass problems. All scores
remain pending until the independent audits.

## H70 · adaptive stopping replay · prospective 2026-12-21 UTC

The H65 schedule logs contained 564 evaluated rounds beyond the
retained iterations out of 3264 total. H67 showed the cost of a
second exploratory fit. Test a different source of economy inside a
single model. Emulate the [AutoGluon AdaptiveES class](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/core/src/autogluon/core/utils/early_stopping.py)
with its default slope 0.3 and intercept 10, capping patience at the
existing 30. The upstream [LightGBM configuration](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/core/src/autogluon/core/models/_utils.py)
also imposes a size-dependent minimum of up to 300. We omit that
minimum to test the class in the existing 100-round envelope.

Use only H68 combined validation curves after terminal audits.
Use the same tasks from H65 schedule as a secondary check. Best
indices start at zero. Update only on a strict logloss improvement.
Stop at the first gap of min(30, round(10 + 0.3 × best index)).
Charge all rounds through the trigger. Reconstruct the baseline
retained round and stopping length. Require ≥32 tasks, ≥5% fewer
aggregate rounds, geometric internal loss ratio ≤1.002 and no task
above 1.02 for the combined arm. Separately count rounds weighted
by trees per iteration. No elapsed-time, AUC or generalization claims.
No external scores, new fits, policy search or changed live limits.
Six synthetic tests passed including tie, late recovery and cap cases.
Read-only extraction with pinned manifests and one local replay with
a 30 s bound. Script SHA256
1c166c8fa95dfdc742d8df696c6bb8554ac049b2fa7133df6b0cac8b80f52b21.

## H68–H70 · audited results · 2026-12-21 UTC

38/38 jobs completed, with 76 new fits and 76 reused controls.
[Ruthenium](h68-ruthenium.json), [Copper](h68-copper.json) and
[Dysprosium](h68-dysprosium.json) finished at 21:16:32, 21:22:00 and
21:13:23 UTC respectively. All workers exited. Independent framework
audits verified each pinned 1520-entry stage and 1516-entry reference,
including matched data fingerprints, canonical settings, trees, labels,
probabilities, exports and budgets. Median job duration was 37.9 s and
maximum 423.3 s including both fits. Mean sampled root fractions were
0.850282 for Rows (12825 nonconstant roots) and 0.850321 for Combined
(12056). Recomputed all paired summaries independently. Two additional
synthetic tests cover control mismatches and separate decision rules.

**H68.** The [combined model](h68-summary.json) passed against native
and against Rows. The primary comparison against Schedule missed the
binary AUC criterion, so the overall incremental hypothesis failed.
All comparisons use the same 22 binary and 16 multiclass tasks on
explored outer fold 3. Positive AUC and negative geometric logloss
changes favor the first model. Counts are wins, ties and losses.

| Comparison | Binary W/T/L | Mean Δ AUC | Multiclass W/T/L | Δ logloss |
| --- | ---: | ---: | ---: | ---: |
| Combined vs Schedule | 12/0/10 | +0.000679 | 10/0/6 | −2.65% |
| Combined vs Rows | 13/1/8 | +0.001304 | 14/0/2 | −6.83% |
| Combined vs Native | 13/1/8 | +0.001910 | 10/0/6 | −8.86% |
| Rows vs Native | 12/0/10 | +0.000605 | 6/0/10 | −2.18% |

The interaction was +0.000073 AUC and a 0.995215 logloss ratio of
ratios. The marginal sampling effect was similar at both leaf limits.
For Combined vs Schedule the median changes were +0.000178 and −0.67%.
Omitting one task at a time gave mean AUC changes from +0.000061 to
+0.001352 and geometric logloss reductions from 1.66% to 3.05%.
Against Native the median changes were +0.000319 and −1.01%.
Excluding Covertype in that sensitivity check left a 4.01% reduction.
All tasks remain in the reported comparisons. No inference about
full search, all ten folds or the omitted Dionis task.

**H69 failed the internal win criterion.** On 16 tasks cross-fitted
calibration reduced geometric validation logloss by 1.43% with eight
wins and eight losses. The worst increase was 12.27% on mfeat-factors.
Four pairs of half-sample temperatures fell on opposite sides of 1.
The full-validation temperature exceeded 1 on eight tasks. Median
calibration block time was 0.138 s, maximum 1.658 s including the
extra validation prediction. A separate calculation using powers of
probabilities and a manual row permutation confirmed cross-fitted
losses, scaled exports and invariant argmax. Descriptively, external
logloss fell 3.00% with ten wins and six losses. External labels did
not enter parameter or gate choices.

**H70 fell short of the 5% round target.** Pushed 653fcc41 before
the [replay](h70-summary.json) from [Ruthenium](h70-ruthenium.json),
[Copper](h70-copper.json) and [Dysprosium](h70-dysprosium.json).
Verified the extraction source and stage hashes. The local rule
matched the pinned upstream AdaptiveES class with max_patience=30
on 1000 synthetic histories and all 76 real curves. Combined used
3249 of 3369 rounds (−3.56%, 13 shortened runs). Schedule used 3113
of 3264 (−4.63%, 14 shortened runs). No retained iteration changed.
Class-weighted tree counts fell from 17024 to 15608 (−8.32%) and
16683 to 15099 (−9.49%) respectively. These are replay estimates.
No measured speedup or additional training.

## H71 · confidence threshold for calibration · prospective 2026-12-21 UTC

The disagreement between H69 half-sample estimates and the internal
loss increases suggest sampling noise. Test one conservative rule on
the same frozen internal predictions. On each calibration fit half,
compute the per-row logloss derivative at inverse temperature 1 as
the probability-weighted mean log probability minus the log probability
of the observed class. Use the already fitted H69 half temperature
only when the absolute mean derivative exceeds 1.96 sample standard
errors and the proposed change opposes the gradient. Otherwise keep
identity. This normal approximation is a heuristic, particularly
with rare labels. No threshold search or formal significance claim.

Pool the predictions on the opposite halves using the exact H69
permutation. Require all 16 tasks, at least 1% geometric reduction
against unscaled validation logloss, more wins than losses (1e-8
tolerance) and no degradation over 2%. Compare to unguarded H69 as a
secondary check. This exploratory reuse of validation records provides
no independent confirmation. Read only internal probabilities and
metadata after manifest verification. No external arrays, new model
training or temperature optimization. One worker per host, eight-thread
limit, 60 s per extraction and 30 s local summary. Two synthetic tests
passed including held-half isolation. Script SHA256
928eb53ccab34f7957a3c795613f0d540f9fbb73442a4c62db35a559d84dfa36.

### H71 · audited results · 2026-12-21 UTC

Pushed b60bfe34 before execution. Checked each pinned H68 manifest
and the H71 script hash before reading the validation arrays on
[Ruthenium](h71-ruthenium.json), [Copper](h71-copper.json) and
[Dysprosium](h71-dysprosium.json). A second calculation using KFold,
log-softmax and a sign test on the temperature direction reproduced
every guarded loss to within 1.2e-16. The first local comparison
helper expected a loss_ratio field. Corrected the readout for the
H71 ratio field and confirmed counts and geometric means separately.

The [rule](h71-summary.json) applied temperature scaling on 18 of 32
halves. Against unscaled validation probabilities, it won 8, tied 6
and lost 2. Geometric loss fell 1.64%. Both degradations exceeded the
2% limit, at +3.23% on Shuttle and +12.80% on mfeat-factors.
Against unguarded H69 the change was −0.21% (6 wins, 8 ties, 2 losses).
**H71 failed the harm limit.** No additional temperature thresholds
were tested. The check used only internal predictions.

[Paired outer comparisons](h68-leaf-sampling-outcomes.html) support
further study of the combined single model on multiclass tasks.
For binary tasks the incremental value of sampling remains uncertain.
The calibration and stopping variants failed their prospective gates.
No changes to model defaults, shared installations or evolutionary
search. The four local test modules passed 14 tests with three
host-only skips. Each server had already passed those three tests.

## H72 · adaptive LightGBM learning rate · prospective 2026-12-22

Run exactly 50 rule experiments in a separate clean Git copy using
[codex-autoresearch](https://github.com/leo-lilinxiao/codex-autoresearch/tree/0089369d803a2f3fa2a804aaf854c194cbc00241)
in foreground Goal mode. Only rate_policy.json is editable during
the search. The [local controller preparation](../../../examples/advanced/diagnostics/rate_controller.py)
defers the target stop and its corresponding active-state check until
iteration 50 in a private tool copy. Retain the 0.99 objective, guard,
reversion, crash and Git history checks. A synthetic score 0.98 was
retained and a subsequent 1.10 reverted without stopping at 0.99.
The initial synthetic commit required configuring the repository-local
identity in the two fresh copies. Global configuration was unchanged.

[Plan](h72-rate-plan.json) on the same 38 H68 tasks, OpenML fold 3,
seed 104732. Minimize the geometric mean across tasks of validation
logloss at the retained iteration divided by H68 combined validation
logloss. Baseline 1.0, goal ≤0.99, including binary tasks scored by
logloss. Only the internal validation data enter the search. No outer
estimates or AUC claims. This adaptive reuse of the same validation
records gives a development result with selection bias.

Use four new constant-rate fits per task plus the verified 0.1 control.
[LightAutoML](https://github.com/sb-ai-lab/LightAutoML/blob/2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a/lightautoml/ml_algo/boost_lgbm.py)
uses 0.01, 0.02, 0.03, 0.04 and 0.05 at inclusive upper thresholds
10000, 20000, 100000, 300000 and above. Transfer only this step rule,
keeping FEDOT's 100 rounds instead of the upstream 1200–3000. Also
measure 0.075, 0.15 and 0.2. The latter is the FEDOT search-space
upper bound. Eleven H68 controls retained round 100. Smaller steps
may underfit. Compare direct transfer, flatter steps, faster rates
and conditional changes driven by TRAIN rows, leaf cap and rows per
allowed leaf. No task names, validation results or label information
are inputs to the deployed form of a rule.

Train each distinct task-rate cell just once on its original host.
Reuse it exactly for every policy assigning that rate. Each policy
must assign a measured rate on all 38 tasks. Count distinct assignment
vectors. No interpolation or imputation. Start with simple hypotheses
then refine from measured results. Record all 50 attempts. Require
strict improvement and guard success for retention. Separate the cost
of building the measurement table from the cost of replaying policies.
Verify that the reported winner and each trial match the retained
measurements independently. Include per-task sensitivity checks.

Keep adaptive leaves, 0.85 sampling each round, minimum 20, patience 30,
one worker per host, eight threads, 324 s per fit, 3240 s computation,
3600 s AMLB training and duration, 3900 s parent guard plus five seconds
termination grace. Use new isolated learning-rate-20261222 copies.
Export the direct LightAutoML rate arm to AMLB regardless of performance.
Other new arms only check inference on a TRAIN slice. No use of external
scores for policy selection. Validate the original H68 manifest, labels
and ordered fit/validation fingerprints, canonical settings except rate,
all retained trees, root counts, curves, rounds, process and time bounds.
Retain failures without retries. Missing cells cannot be assigned.
Protocol SHA256 d02e9682079e50f38a28a7c8cfb63ff78c778a5ac5f92f9bc61970c3bbb0b89c.

Local tests passed five with three host-only skips. Each host passed
all eight including binary, multiclass, categorical and larger synthetic
cases and split corruption rejection. Synthetic AMLB transport and a
separate audit passed on all hosts. All main measurements are pending.

### H72 launch · 2026-12-22 UTC

Pushed f42eedb9393e92c6b38e85bf15496c2c5489471b before any main
measurements. Foreground run 6ec66409b18c4583b0e1d35a1ab0c6fc
initialized with baseline 1.0, goal 0.99 and a 50-iteration limit.
The official Codex Goal was created after initialization. Each new
stage has 1524 verified files. Checked parent and framework child
paths, eight-thread settings and no defaults overlays. All stages
ran in isolated learning-rate-20261222 copies.

| Host | Tasks | UTC start | Queue PID | Manifest SHA256 |
| --- | ---: | --- | ---: | --- |
| Ruthenium | 13 | 08:25:10 | 105420 | 14bf8a0871221f107f57c0324b3c6bb580a246c71c1f69d84858c22f5f00d7b3 |
| Copper | 13 | 08:25:15 | 2255670 | 29dc882d523cff07a512a0620dd0017036dfa365248bb56ede0adba2a047ce76 |
| Dysprosium | 12 | 08:25:07 | 88486 | e31dfd95ad2856343e58a9661a3a3d9cfbd8e1ff479c1d25f9bab89895364fc1 |

### H72 results · all 50 iterations completed on 2026-12-22

**Target met.** Trial 11 first crossed 0.99 at 0.9885247232. Trial 48
reached **0.9791249454**, a 2.0875% reduction in the geometric mean
validation logloss ratio relative to H68. The search continued through
trial 50. The median task ratio was 1.0, with 14 improvements, nine
unchanged tasks and 15 regressions. All comparisons use the same internal
validation rows of the fold 3 TRAIN partition. Dionis remains outside
this 38-task panel after the H63 timeout.

#### Measurements and verification

[Ruthenium](h72-ruthenium.json) finished 13 jobs at 08:50:58 UTC,
[Copper](h72-copper.json) finished 13 at 08:56:35 and
[Dysprosium](h72-dysprosium.json) finished 12 at 08:47:14. All workers
were absent by 08:58. The median AMLB job took 49.75 s and the longest
735.3 s including all four new fits. The maximum measured time for one
arm was 214.542 s. All jobs passed the process and training budgets.
There were no missing measurements, timeouts or retries. The 152 new
fits and 38 frozen H68 controls cover five measured rates per task.
The 50 policies made 1,900 exact lookups without interpolation or
further training. The direct LightAutoML size rule was the preassigned
AMLB export. External predictions and scores were excluded from selection.

Each host verified 1,524 stage files and the 1,520-file H68 reference.
Audits matched TRAIN labels, ordered split fingerprints, model settings
apart from rate, tree counts, sampled root counts and validation curves.
The original Dysprosium audit stopped on mfeat-factors because it assumed
the saved round count equalled the index of minimum loss. A separate
[read-only audit](../../../examples/advanced/diagnostics/audit_rate_retention.py)
reconstructed the 1,440 fit and 360 validation rows from cached OpenML
task 12 TRAIN data, matched both fingerprints and predicted with all
five saved boosters. At 0.15 and 0.2 the saved boosters contained 93
and 74 rounds, while the curve minima occurred at 98 and 93. Their
replayed losses matched entry 100 within 1e-12 at 0.13423804036362452
and 0.1302066985598202. We used those verified values. The remaining
188 cells met the original round check. The underlying library cause
is unresolved. No source or result in a started stage changed.

#### What the 100-round budget supports

| Trial | Rate policy | Validation ratio to H68 |
| ---: | --- | ---: |
| 1 | LightAutoML size steps | 1.526554 |
| 2 | Constant 0.075 | 1.015129 |
| 3 | Constant 0.15 | 0.994455 |
| 4 | Constant 0.2 | 1.023118 |
| 11 | 0.075 through 1,000 rows, 0.1 through 5,000, then 0.15 | 0.988525 |
| 46 | Trial 48 without the density condition | 0.981311 |
| 48 | Size and rows per allowed leaf | 0.979125 |
| 50 | Best rule using only TRAIN size | 0.979966 |

The direct LightAutoML schedule retained round 100 on 34 tasks and
lost to H68 on 34. This is consistent with insufficient progress at
small steps within 100 rounds. LightAutoML uses a much longer budget.
This transfer test cannot rank the frameworks.

Apply the [winning rule](h72-best.json) in order, stopping at the first
match. Here n counts all TRAIN rows before internal splitting and L is
the H68 leaf cap. Sampling stayed at 85% each round with patience 30.

| First matching condition | Rate |
| --- | ---: |
| n ≤ 1,000 | 0.075 |
| 1,000 < n ≤ 5,000 | 0.1 |
| 1,280 < n/L ≤ 1,536 | 0.075 |
| 20,000 < n ≤ 50,000 | 0.2 |
| 65,536 < n ≤ 100,000 | 0.075 |
| Otherwise | 0.15 |

The rule assigned 0.075, 0.1, 0.15 and 0.2 to 11, 9, 14 and 4 tasks.
The density condition changed only adult and KDDCup09_appetency
relative to trial 46. Trial 48 beat the best size-only trial by just
0.084 percentage points. H68 sets the leaf cap from n, so this design
cannot isolate an independent effect of tree complexity.

#### Sensitivity and decision

Ratios were 0.990984 on 22 binary tasks and 0.963050 on 16 multiclass
tasks, both using logloss. The largest reductions were on Shuttle
(18.25%), jungle_chess_2pcs_raw_endgame_complete (17.74%) and Covertype
(14.96%). Removing these three together raises the ratio to 0.993087,
missing the target. Four increases exceeded 2% on Robert (6.42%),
Helena (4.63%), Fashion-MNIST (3.47%) and Volkert (3.36%).

Omitting any single task gave 0.976922–0.983910 for the fixed winner.
Reselecting from the frozen 50 rules plus H68 on the other 37 tasks
gave a geometric mean held-out ratio of 0.987398. Trial 48 won 36
selections, trials 41 and 50 one each. The menu itself used all 38
tasks during development. This sensitivity check still carries selection
bias. Keep the candidate experimental. Independent validation would
need a frozen rule and fresh data. No model or default changed.

#### Reproducibility

The [history](h72-history.json) contains 50 distinct assignment vectors,
all verified. Trials 3, 5, 11, 29, 31, 33, 36, 37, 38, 39 and 48 improved
the retained score and passed guards. The controller reverted all 39
other trials. We checked each trial parent, changed path, verification
log, guard when applicable and exact rollback tree. The clean isolated
copy completed at 09:00:54 UTC on a7caa2eb110c292406ed94a39534483f3955c0de.
The policy in the publication branch stays at the H68 baseline.

Run `python examples/advanced/diagnostics/audit_rate_policies.py` from
the repository root to reproduce the [summary](h72-summary.json) from
the host exports and history. Seven publication tests passed, including
duplicate, truncation, guard, loss and rollback corruption checks.
[Selected iterations](h72-rate-outcomes.html) show the retained gain.

## H73 and H74 · prospective 2026-12-22 UTC

Test the [frozen H72 winner](h72-best.json) on all nine remaining
OpenML folds of the same 38 tasks. [Protocol](h73-rate-transfer-plan.json)
SHA256 8dc21c94182ef333ec6e67c476b3a7d9a86f528e04e8a109b43bc8b40a63e7bf.
Run 342 isolated AMLB single-node diagnostics, 117 on Ruthenium, 117
on Copper and 108 on Dysprosium. Keep the model seed 104732 constant
across folds to vary only the partition. No fold 3, Dionis, full
evolutionary search, failed-job retries or default changes.

**H73.** Compare H68 combined (0.1) to trial 48 at the actual TRAIN
size and H68 leaf cap, with unchanged sampling, preprocessing, patience
30 and maximum 100 rounds. Share one model when rates coincide.
Export trial 48 unconditionally. The primary metric is the geometric
mean of paired internal validation logloss ratios, first across folds
within each task, then equally across tasks. Require all 342 pairs and
a ratio ≤0.99. Report per-fold and per-task variation, binary and
multiclass results and sensitivity excluding the three largest H72
gains (Shuttle, jungle_chess_2pcs_raw_endgame_complete and Covertype).
These are new partitions of explored tasks. TRAIN rows overlap across
folds. The folds provide no independent sample of new tasks.

After all queues finish, separately describe paired outer binary AUC
differences, multiclass logloss ratios and all-task logloss ratios.
Only H68 and frozen H72 receive the outer features. Keep the results
out of adaptive choices, follow-up rules and promotion decisions.

**H74.** A constant 0.15 improved the H72 aggregate over 0.1 while
0.2 hurt. Test whether faster initial progress followed by smaller
corrections can help without increasing the sum of steps at 100 rounds.
Use one fresh model per job at 0.15 through round 50 and 0.05 from
round 51. Allow early stopping as usual. Observe the actual booster
rate before every update and verify trace length against the validation
curve. No restart at the switch. Compare validation
logloss to H68 with the same aggregation, requiring complete coverage,
ratio ≤0.99 and no task with a fold-aggregated ratio above 1.02.
Report the comparison to trial 48 separately. No outer H74 inference.
Keep any H74 error and preserve a successful primary pair.

Check predictions of the retained models on their internal validation
rows directly, including ordered labels and split fingerprints. Verify
the curve match, serialized trees, parameters, sampling and process
budgets. One worker per host, eight threads, 324 s per pipeline fit,
3240 s computation, 3600 s AMLB training and duration, 3900 s parent
guard plus five seconds termination grace. No new job starts after
08:55 UTC on December 23, within the 24-hour window ending 10:25 UTC.

The local preflight passed two tests with three host-only skips.
All five passed on each host, including real binary, multiclass and
categorical cases, an identical-rate pair and corrupted rate rejection.
The first synthetic AMLB transport exposed a missing rate_evidence
import in the isolated child. Copied the verified H72 module into
the new child directory and retained the original failure logs.
All three hosts then passed synthetic parent/child transport and
independent probability, export and curve checks before the main run.

### H73/H74 launch and H75 protocol · 2026-12-22 UTC

Pushed 5f508ab762e1e47b9448913c2fbb5a0871749344 before launch.
Verified all 1,533 files per new rate-transfer-20261222 copy. The AMLB
parent used stage vendor, source and harness in that order. The child
prepended the harness. No defaults overlay was active.

| Host | Start UTC | Queue PID | Manifest SHA256 |
| --- | --- | ---: | --- |
| Ruthenium | 10:31:54 | 112729 | 7512d23cc322c9a603ca14a5e3e7b8211b5642680d04f68a64b0c73144660d2b |
| Copper | 10:31:55 | 2292691 | afd24551cabc6d74a5ee98c208b533d71e327a5bb63882e8c7e2da96eecbecfb |
| Dysprosium | 10:31:54 | 96614 | 77718a4088fcebdca4b7c497ea86c3d9c1dfd40a29b21b122878f48daa967f66 |

**H75.** H72's four internal regressions above 2% all occurred on
tasks with at least ten classes at rate 0.15. Multiclass boosting
builds a tree per class per round and each class has fewer positive
examples on average as class count grows. Test a single cap using a
new policy input, the number of classes in TRAIN. When it reaches
ten, cap the trial 48 rate at 0.1. Leave every other decision alone.
Use the exact measured H68 and H73 internal losses of each of the
342 cases. No new fits, external scores or threshold search. This
idea uses the original development fold. It was registered during
queue execution before reading any main H73/H74 performance.

Require all 342 cases, at least three tasks with a changed decision,
a geometric ratio ≤0.99 against trial 48 on changed tasks, more wins
than losses there at a tolerance of 1e-8, no changed-task ratio over
1.02 and an overall ratio ≤0.99 against H68. Aggregate folds within
task as in H73. Also report the full-panel ratio against trial 48.
Keep the original H73 results unchanged.
Three local tests passed, including equal task weighting, the class
boundary, a missing secondary cell and rejection of external inputs.

## H76 and H77 · prospective 2026-12-22 UTC

The first H73/H74 fold (0) has 38 completed jobs. Separate audits
checked the three stage pins and all 1,533 entries per stage, command
lines, budgets, models and internal validation predictions. On this
fold the same four tasks as in H72 regressed above 2% under trial 48.
A TRAIN-only inspection of stored leaf values after the initial class
trees found absolute updates above 0.1 in all five H68 controls with
at least ten classes. On Helena the maximum was 3.49421 at rate 0.1
and 12.05438 at 0.15. Fashion-MNIST had 2,448 leaf counts at or below
20 out of 49,351 post-initial leaves in the control. These observations
motivate two distinct interventions. No external comparisons have been
used. H73–H75 remain open pending all nine folds.

[Plan](h76-leaf-stability-plan.json) SHA256
96d095787ef8c674432e493f7c79af9a3d47248a96e76e349e636bad4d0f371d.
Use all five tasks with at least ten classes on folds 1, 2 and 4–9.
Exclude both development folds 0 and 3. Reuse each original H73
combined control exactly, matching labels, split fingerprints, validation
rows and canonical parameters. Keep H68 leaves, rate 0.1, 85% row
sampling, patience 30, at most 100 rounds and seed 104732.

* **H76** sets max_delta_step to 1, bounding the magnitude of the
  Newton update before applying the rate. Check that the post-initial
  maximum is at most 0.1 plus 1e-9 and that the limit binds on every
  task in at least one fold. Export this arm unconditionally to AMLB.
* **H77** sets path_smooth to 20 alone, matching the existing minimum
  leaf support. Small nodes borrow more of the parent's output. Check
  the serialized parameter and changed leaf outputs on every task.
  Use only a TRAIN slice for the prediction check.

Each intervention must have 40 valid internal validation comparisons,
a geometric logloss ratio ≤0.99 against H68, at least three winning
tasks with tolerance 1e-8, and no task ratio above 1.02. Aggregate
folds within task first. No additional values, combination search or
outer selection. Report the two decisions separately. H73–H75 retain
their original gates. Jobs use the same per-fit and job limits and
deadline as H73. Each new copy must pass preflight and wait for its
H73 queue to finish before training. Two local tests passed with two
host-only skips.

### H73–H75 internal results · 2026-12-22 UTC

All 342 AMLB jobs completed. Ruthenium finished 117 at 13:42:59,
Copper 117 at 14:12:37 and Dysprosium 108 at 13:09:12 UTC. No worker
from this stage remained at 14:14:20. The 945 fits comprise 342 controls,
261 distinct frozen candidates and 342 decay models. The 81 identical
assignments shared the original fit. No missing arms, retries or timeouts.
Median AMLB duration was 37.3 s, maximum 578.4 s. The slowest recorded
arm took 207.803 s. Separate audits verified all pinned files, settings,
splits, labels, curves, actual rate traces and probability arrays on
[Ruthenium](h73-ruthenium.json), [Copper](h73-copper.json) and
[Dysprosium](h73-dysprosium.json). A second calculation using differences
of log losses reproduced the three overall ratios within 1e-12.

[Internal validation](h73-internal-summary.json) uses the geometric
mean of paired logloss ratios on nine folds per task. The counts
refer to the 38 task means. Each fold's stopping decisions also used
its validation labels. Trial 48 and H75 use the predeclared TRAIN size
and class count. The validation rows overlap between partitions.

| Comparison to H68 | Ratio | W/T/L | Decision |
| --- | ---: | --- | --- |
| H73 frozen trial 48 | 0.988597 | 13/9/16 | Pass |
| H74 two-stage decay | 1.017781 | 6/0/32 | Fail |
| H75 class-count cap | 0.984796 | 13/13/12 | Pass |

**H73.** The 1.14% reduction is smaller than the development estimate
of 2.09%. Each fold improved in aggregate, with six of nine reaching
1%. Ratios ranged from 0.980913 to 0.997632. The 22 binary tasks
averaged 0.990054 and 16 multiclass tasks 0.986598. Removing the
three largest development gains leaves 0.995241. Shuttle reversed
direction with a 9.24% increase. The median task was unchanged.

**H74.** 300 of 342 fits reached the rate change. The schedule lost
to H68 on every fold in aggregate and to trial 48 by 2.95% overall.
APSFailure had the largest task regression against H68 at 19.88%.
Closing this fixed decay schedule.

**H75.** Pushed 0583a0f4 before the internal comparison. The cap
changed 36 of 342 decisions and reduced geometric loss relative to
trial 48 by 3.59% on those four tasks and 0.38% over the full panel.
The reductions on Fashion-MNIST, Helena, Robert and Volkert were
2.71%, 4.51%, 4.25% and 2.89%. H75 simply kept the baseline on
these four tasks. It has no separate outer comparison.
### H73 descriptive outer audit · 2026-12-22 UTC

After all three queues finished, rechecked each manifest, model and
internal result before scoring both frozen probability arrays. The
first CSV score check on Copper flagged Covertype. The fixed diagnostic
floor of 1e-15 differs from sklearn's float64 epsilon. Three Covertype
folds exceeded 1e-5 score difference despite matching probabilities
within 1.2e-16. The [export auditor](../../../examples/advanced/diagnostics/audit_transfer_export.py)
recomputed both arms with sklearn, verified both clipping formulas
directly and checked the AMLB CSV class order, labels, probabilities,
argmax and scores. No stage edits, fits or score-dependent choices.
All 342 exports passed. The paired files preserve both conventions for
[Ruthenium](h73-outer-ruthenium.json), [Copper](h73-outer-copper.json)
and [Dysprosium](h73-outer-dysprosium.json).

[Outer summary](h73-outer-summary.json) for trial 48 against H68 on
the [nine folds](h73-rate-transfer.html). The all-task logloss ratio
was 0.990379 with sklearn and 0.990377 with the fixed floor. The
aggregate favored trial 48 on seven folds. On binary tasks mean AUC
rose 0.000868 (9 wins, 6 ties, 7 losses). Multiclass geometric logloss
fell 0.69% (6 wins, 3 ties, 7 losses). A separate pooled calculation
matched the equal-task analysis within 1e-12. These estimates are
descriptive. Fold 3 TRAIN already included rows from the other test
partitions. No independent-dataset, speed or full-search claim.
### H76/H77 launch · 2026-12-22 UTC

Pushed 77d7b3c39e511fc03301dcd3431ebbb2a0a0e2ac before the new runs.
Each host finished its own H73 queue, passed four tests including
real 10- and 100-class synthetic fits, synthetic AMLB transport and
a separate check against its original transport control. Checked
1,541 files in each leaf-stability-20261222 copy, including the saved
H73 child and the new diagnostic child. Verified isolated parent and
child paths and absence of overlays.

| Host | Start UTC | Jobs | Queue PID | Manifest SHA256 |
| --- | --- | ---: | ---: | --- |
| Ruthenium | 13:46:38 | 8 | 130456 | 0631b7ca5949613027022b09571c2228475a70229273ec12bff8e06490f62d47 |
| Copper | 14:16:20 | 8 | 2362735 | bb64b9c6b7afb5992e72dadebecfa46f73c863687f9bf402e3ca3d0148290051 |
| Dysprosium | 13:11:16 | 24 | 114328 | 923bb5a210815b8edef50f54f69eb750e3a0c9abb6335b93e0d213417e4c286d |

## H78 and H79 · prospective 2026-12-22 UTC

The H73–H75 internal results reuse the early-stopping validation
rows for scoring. Test whether the H75 improvement survives when
stopping and assessment use distinct rows, and whether a second fit
can reclaim the data reserved for early stopping. This adapts the
refit strategy used by AutoGluon and exercised in H60 to the actual
H75 single-node policy. No ensemble or second serving model.

[Protocol](h78-nested-refit-plan.json) SHA256
50957d8545fb5efbb8c350f2ffa1c131d55b68e3d208753cf993295c75a2dc28.
Use only the OpenML fold 3 TRAIN partition of the same 38 tasks.
Make three stratified assessment folds with shuffle seed 104878.
Each of 114 AMLB jobs uses two thirds of TRAIN for development and
one third for assessment. Compute H68 leaf caps and H75 rates on the
actual development size. Within development, fit the H68 and H75
policies with native FEDOT stopping, sampling and the 100-round
ceiling. When the policies agree share one pair of fits. Refit each
distinct policy on all development rows with evaluation disabled and
n_estimators equal to its own retained round count. Model seed 104732.
Only the prescribed H75 refit supplies the mandatory AMLB export.
Ignore external estimates. Jobs and all trained subsets are new.

Pool all assessment rows once per task, then take the geometric mean
of task logloss ratios. H78 compares H75 refit against H75 stopped.
H79 compares H75 refit against H68 refit. Each requires all 38 tasks,
a ratio ≤0.99 and more wins than losses (1e-8 tolerance). Separately
report H68 refit vs stopped, the two stopped policies, binary and
multiclass comparisons and incremental costs. Require disjoint
assessment partitions, consistent labels, matching fit fingerprints
within each mode, exact budgets, serialized tree counts, finite ordered
probabilities and absence of an evaluation set on refit. Retain all
failures. Same time bounds, worker limits and cutoff as H73.

The new split separates stopping from assessment for each model.
All tasks and their labels were previously explored. This is an
internal development check. No claims of independent validation.
Local tests passed two with three host-only skips. Ruthenium passed
all five, including real binary and multiclass fits, corruption of
the fold assignment, the synthetic AMLB transport and separate audit.
Require each host to finish H76/H77 and pass its own tests before
training in the new nested-refit-20261222 copy.

### H76/H77 results and H78/H79 launch · 2026-12-22 UTC

All 40 jobs completed. [Ruthenium](h76-ruthenium.json) finished at
14:23:25, [Copper](h76-copper.json) at 14:28:58 and
[Dysprosium](h76-dysprosium.json) at 14:38:29 UTC. Independent audits
verified all 1,541 new and 1,533 reference files per host. We matched
the H73 TRAIN controls, splits, validation probabilities and model
settings. Eighty new models and 40 shared controls. Median job duration
90.1 s, maximum 526.1 s. No failures or retries.

[Both interventions passed](h76-summary.json). Each improved validation
logloss in 38/40 pairs and on all five task averages. The values below
are percentage changes against H68, averaged geometrically over eight
folds per task. The validation rows also determined early stopping.

| Task | H76 bounded updates | H77 path smoothing |
| --- | ---: | ---: |
| Fashion-MNIST | −1.69% | −1.39% |
| Helena | −4.86% | −1.28% |
| Robert | −2.25% | −2.03% |
| Volkert | −1.19% | −0.54% |
| mfeat-factors | −1.95% | −4.24% |
| All five | −2.40% | −1.90% |

The maximum post-initial update magnitude was 0.1 in the bounded arm.
1,157,657 leaf values reached the limit within 1e-9. All 40 smoothed
models differed from their controls in the serialized post-initial
leaf values. A second calculation over all pairs confirmed both
ratios within 1e-12. Neither experiment selected on outer scores.

For H78/H79, pushed a2023de264218784cfa4616dcbffca53e20e4508 before
the main runs. Each server passed all five tests, synthetic AMLB
transport and an independent refit check. Verified 1,541 pinned files
per new stage and the parent and child paths without overlays.

| Host | Start UTC | Jobs | Queue PID | Manifest SHA256 |
| --- | --- | ---: | ---: | --- |
| Ruthenium | 14:28:25 | 39 | 134748 | 220b6d68ef76bd950d3996deccb08765fe1e289a6c4f406cc0ea814e40f5e3e5 |
| Copper | 14:31:39 | 39 | 2369506 | 5ffa6df8c69ffc114dd059f748bcdc307c5077a4897c09f084059a11f2606938 |
| Dysprosium | 14:41:32 | 36 | 121801 | a7d091b57dd60806afde025f7ec03d30a731b35636ac658f1264ea278ee9d4b1 |

## H80 and H81 · prospective 2026-12-22 UTC

H76 and H77 each improved all five high-class-count task averages,
but those validation rows controlled stopping. Test transfer to the
separate H78 assessment partitions after refit. Use all 16 multiclass
tasks from the original panel. Compare the five tasks with ≥10 classes
as the primary cohort and the other eleven separately for transfer risk.
The two cohorts were fixed from the H72 TRAIN class counts before
looking at H78 performance. [Plan](h80-nested-stability-plan.json)
SHA256 797fa0b97ee7022de1a7774b5a03bef9fe62cf905f77a90681a85bd394793f3c.

Use the same H75 rate and H68 leaf schedule at each actual development
size. Test max_delta_step=1 (H80) and path_smooth=20 (H81) separately.
Each intervention gets its own stopping fit and all-development refit
with its retained horizon. Verify the parameters, post-initial update
bound for H80, identical partitions, class order, fingerprints and
saved probabilities against the original H78 H75-policy control.
Reuse controls exactly. The bounded refit supplies the mandatory
AMLB export unconditionally. No external comparisons.

Pool assessment logloss within task as in H78. For each intervention
require complete primary coverage, ratio ≤0.99 against the adaptive
refit, more wins than losses at tolerance 1e-8 and no individual task
ratio above 1.02. Report the same check separately for transfer to
the other eleven tasks. Compare stopped models descriptively. No
combination or threshold optimization. Forty-eight jobs in separate
nested-stability-20261222 copies. Keep H78 budgets, one worker per
host and the cutoff. Require completed corresponding H78 jobs and
host preflight before running. One local test passed with two
host-only skips.

### H78/H79 results and H80/H81 launch · 2026-12-22 UTC

All 114 H78 jobs and 378 fits completed. The three queues ended at
15:34:12 on [Ruthenium](h78-ruthenium.json), 15:51:11 on
[Copper](h78-copper.json) and 15:20:21 UTC on
[Dysprosium](h78-dysprosium.json). Median job duration was 41.2 s,
maximum 431.2 s. The separate framework audits checked all stage
pins, model parameters, matched splits, horizons, row order and
probability arrays. Every TRAIN row received exactly one assessment
prediction per policy. The 39 identical policy assignments shared
their stopped and refitted models.

[Paired results](h78-summary.json) use pooled assessment loss within
each task. Recomputing weighted sums from the three parts verified
each geometric ratio within 1e-12.

| Comparison | Ratio | W/T/L | Decision |
| --- | ---: | --- | --- |
| H78 H75 refit vs H75 stopped | 0.981416 | 34/0/4 | Pass |
| H79 H75 refit vs H68 refit | 1.023886 | 10/13/15 | Fail |
| H68 refit vs H68 stopped | 0.958420 | 38/0/0 | Secondary |
| H75 stopped vs H68 stopped | 0.999895 | 9/13/16 | Secondary |

Refitting improved the H75 policy by 1.86% and the constant 0.1
control by 4.16%. On binary tasks the H78 ratio was 0.982061 and on
multiclass tasks 0.980529. Omitting one task at a time gave H78 ratios
of 0.964655 to 0.988118. For H79 the corresponding range was 0.994507
to 1.029479. The development size changes between H73 and H78 can
cross a leaf or rate threshold. On Shuttle the rate became 0.2.
The refitted H75 loss of 0.002930 compared to 0.000975 for H68.
The control won the refitted comparison in aggregate. The single-node
result supports studying the cost of the refit procedure.

Summed across 114 development partitions, the H68 stopping fits took
2,190 s and the refits another 2,074 s. For H75 the corresponding
sums were 2,206 and 2,118 s. These are policy costs with shared cells
charged to each policy. They include observation and inference, and the
last refit per job also made the mandatory AMLB export. No speed claim.

H80/H81 started after pushing e42f38ebc5489f3472deb1e4d32697e6570a6e4f.
Each host verified 1,549 files and completed H78 before running three
preflight tests, synthetic AMLB transport and a separate matched audit.
Confirmed isolated parent and framework child paths without overlays.

| Host | Start UTC | Jobs | Queue PID | Manifest SHA256 |
| --- | --- | ---: | ---: | --- |
| Ruthenium | 15:37:16 | 12 | 141862 | 9a3f9f2c0fb8b3e56eda5c67bf7ae582bec0015dd795e68b3dd13244ded68b64 |
| Copper | 15:54:55 | 18 | 2395346 | aa8f0feb7757f1ec1853edccb7dba011d5daeac2a1549ee0b201da22dabb821b |
| Dysprosium | 15:31:44 | 18 | 127982 | ef2676f3c303d7f83cbbbcd5ed4144400d2fe68b19a6259fe2f3a0a29df50792 |

## H82 and H83 · prospective 2026-12-22 UTC

The H78 constant-rate comparison favored refit on every task, but
its pilot plus refit consumed 17,690 nominal rounds across 114 parts.
Can a single full-development fit recover most of this quality?
[Plan](h82-one-pass-plan.json) SHA256
9d7fed9cfb976b487da4a8b8d1d5c2b15eb2375d650fb3eaee1da597663d3ff2.

* H82 trains once at rate 0.1 for 100 rounds on all development rows.
* H83 uses the median pilot horizon observed on the other tasks of
  the same type (binary or multiclass) and size band (up to 5,000
  development rows or larger). Use all three parts of each eligible
  donor, exclude every part of the target task, round to nearest with
  ties to even. This is a fixed cross-task prior. The H78 pilot horizon
  on the target only determines reuse of an identical saved fit.

Use all 38 tasks and the three frozen H78 partitions within fold 3
TRAIN. Preserve H68 settings, match all-development fingerprints and
verify the disabled evaluation set, requested budget, actual trees and
ordered assessment predictions. Each job only trains missing horizons.
Reuse the H78 refit at 100 in 23 cases and at the transferred length
in four. There are 201 new fits. Supply the last new model as the
mandatory AMLB export. Ignore external estimates.

For each one-pass strategy require 38 complete tasks, pooled assessment
logloss ratio ≤1.01 to H78 control refit, no task above 1.05 and at
least 20% fewer total nominal rounds. Sum the actual pilot validation
curve lengths and requested refit horizons for the control. Charge
each policy its full assigned budget, including reused fits. Report
arm timings separately as descriptive observations. Different data
sizes per round preclude translating round counts into wall savings.
Keep H78 deadlines, fit and job caps, 8 threads and one worker per
server. Use new one-pass-20261222 copies after H80/H81 finish on the
host. Require host preflight. Two local tests passed, two host-only
tests skipped.

## H84 and H85 · prospective 2026-12-22 UTC

H78 gave an unusually consistent TRAIN assessment signal for a second
fit at rate 0.1. H79 also showed that changing the development size
can change the learning-rate rule. Test full-size transfer with a
fixed two-by-two comparison on the original H73 partitions. The two
factors are the learning rate (0.1 or frozen H72 trial 48) and using
all TRAIN rows after early stopping. Preserve the H73 leaf schedule,
seed, row sampling and 100-round limit per fit.

[Protocol](h84-full-train-transfer-plan.json) SHA256
41fc4a18aecaeab7433b85ecd73e40ad0e24e06d73acf5a25958756933b8eb1d.
Use all 38 tasks on the nine folds other than 3. Read the actual
retained iteration count from the matched H73 pilot for each rate.
Train one fresh single-node FEDOT model at each distinct rate with
that horizon and evaluation disabled. Share the fit for the 81
identical assignments. Expected total 603 new fits over 342 AMLB
jobs. Charge the corresponding H73 pilot to each procedure. Export
trial 48 unconditionally. No change to production code.

* **H84** describes the refit effect separately at 0.1 and trial 48.
* **H85** describes trial 48 versus 0.1 after both models use all
  TRAIN rows. Also report the total change from stopped 0.1 to
  refitted trial 48 and the ratio of the two refit effects.

Require all 342 pairs for a complete comparison. Check the original
commands and stage pins, ordered TRAIN and TEST labels, class order,
pilot model settings and counts, matched full training fingerprints
between rates, disabled validation, serialized trees and probability
exports. Verify each AMLB score against its CSV and saved predictions.
Retain smaller actual iteration counts if the builder stops splitting.
Keep partial or failed jobs separate. No restarts or substitutions.

Wait until all three queues finish to compare outer estimates. Use
sklearn logloss with dtype epsilon, geometric mean of ratios over
folds then over tasks. Separately report mean binary AUC differences
and multiclass logloss ratios. Show task and fold variation. These
are descriptive comparisons on explored data with overlapping TRAIN
sets. No adaptive decisions, quality gates or promotion using TEST.
The H73 stopped controls are reused. No additional H73 pilot runs.

Keep one worker, eight threads, 324 s per fit, 3240 s computation,
3600 s AMLB training and duration, 3900 s parent plus 5 s kill grace.
Use fresh full-train-transfer-20261222 copies, start after H82 on
each host and retain the same 08:55 UTC start cutoff on December 23.
Two local tests passed with two host-only skips. Require host tests
and independent synthetic transport checks before admission.

### H80 and H81 results and H82 launch · 2026-12-22 UTC

All 48 jobs passed the process and training checks with 192 new
fits. [Ruthenium](h80-ruthenium.json), [Copper](h80-copper.json) and
[Dysprosium](h80-dysprosium.json) finished at 16:06:36, 16:30:34 and
16:23:45 UTC. No workers remained. Separate audits checked all 1,549
pinned files per stage, the H78 controls, splits, model parameters,
trees and ordered TRAIN assessment predictions. Median AMLB time was
45.85 s, maximum 793.7 s. Independently recomputed all pooled task
ratios using differences of logs.

[Results](h80-summary.json) compare each intervention with H75 on
the same development and assessment rows. Lower logloss is better.
Every row covers three assessment parts per task. The gate applies
to the refitted models.

| Arm and group | Stopped ratio | Refit ratio | Refit W/T/L | Worst refit | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| H80 bounded, ≥10 classes | 0.979150 | 0.985675 | 4/0/1 | 1.00122 | Pass |
| H81 smooth, ≥10 classes | 0.990504 | 0.983110 | 5/0/0 | 0.99987 | Pass |
| H80 bounded, 3–9 classes | 0.988911 | 0.921686 | 3/0/8 | 1.09378 | Fail |
| H81 smooth, 3–9 classes | 0.975982 | 0.948404 | 6/0/5 | 1.04079 | Fail |

The high-class-count group contains five tasks. H80 reduced loss most
on Helena (4.31%) and H81 on mfeat-factors (4.81%). Among the other
11 tasks, Shuttle alone had ratios of 0.34703 and 0.54107. Omitting
it raised the two aggregate ratios to 1.01626 and 1.00315. Both
interventions exceeded the harm limit on Covertype. Keep the two
cohorts separate. These results use repeated development data.

H82/H83 started after a80cd4eedb771f4bd0e35f5687a8970c5c0b716f.
Each host first completed its H80 audit, then passed four tests,
the synthetic AMLB transport and independent one-pass checks. Verified
all 1,549 entries per new copy and the active parent and child paths.
No defaults overlay was active.

| Host | Start UTC | Jobs | Queue PID | Manifest SHA256 |
| --- | --- | ---: | ---: | --- |
| Ruthenium | 16:09:04 | 39 | 146070 | 17e7afb4c59084e6bb0d2f104d9aa59e34d32bfea7678a575afcae2d70871b3b |
| Copper | 16:36:57 | 39 | 2410186 | 84bcb4e6f0b0957a5b9d7015a246564d539c57d0674aec2dd5906de8b272e76c |
| Dysprosium | 16:29:24 | 36 | 134500 | 3370ae3be35d0b6280bac4f32ff13d01870d431f78a2b0e29f31c10b9aa534ec |

## H86 and H87 · prospective 2026-12-22 UTC

The two H80/H81 interventions had different strongest responders among
the five tasks with at least ten classes. Test complementarity directly.
A bound limits extreme Newton steps. Smoothing affects all small leaves,
including updates within the bound. Then test if this combination can
support the uncapped H72 rate schedule.

[Plan](h86-joint-update-plan.json) SHA256
243641a8b66260f7cbab86bc4d9b2d941c95ac3354f886ccab4c6a7f3106cf2b.
Use all five high-class tasks, the three H78 TRAIN assessment parts
and the exact H80/H81 control artifacts. No change to leaf counts,
sampling, model seed 104732, patience 30 or the 100-round limit.
Each new rate gets a pilot and a separate all-development refit at
its retained horizon. This gives 15 jobs and 54 new fits, including
one shared rate on all three mfeat-factors parts.

* H86 combines max_delta_step=1 and path_smooth=20 at rate 0.1.
  Require a pooled assessment ratio ≤0.99 against each single
  intervention after refit, more wins than losses in both comparisons
  and neither comparison above 1.02 on any task.
* H87 keeps both safeguards and restores the unmodified trial 48
  rate. Compare with H86 on all four changed tasks, requiring the
  same ratio, win and worst-task thresholds. The density clause
  precedes the size clause, giving 0.075 on Fashion-MNIST, 0.15 on
  Robert and 0.2 on Helena and Volkert. No rate search.

Require complete evidence, matched splits and labels, verified model
settings and post-initial leaf magnitudes within the learning rate.
Pool held-out TRAIN losses by assessment rows within task and use
geometric means across tasks. Report stopped results separately.
No outer selection. Keep the prior 324/3240/3600 s limits and
3900+5 s parent guard. Use new joint-update-20261222 copies with
one worker and eight threads per host after the H84 queue finishes
there, before 08:55 UTC on December 23. The first local test expected
the size rule to precede density at 42,000 rows. Fixed the test
expectation and added a separate size case. Both local tests pass
with one host-only skip. Require host preflight before running.

### H82 and H83 results and H84 launch · 2026-12-22 UTC

All 114 jobs and 201 new fits completed. [Ruthenium](h82-ruthenium.json),
[Copper](h82-copper.json) and [Dysprosium](h82-dysprosium.json) finished
at 16:49:05, 17:20:22 and 17:07:49 UTC respectively. No workers
remained. Verified each 1,549-file stage before independent model,
budget, partition, label and probability checks. Median AMLB time
was 29.15 s, maximum 366.1 s. Recomputed every donor median while
excluding all parts of the target task. Matched all shared fits and
independently recomputed the [paired results](h82-summary.json).

**Accounting correction.** The prospective 17,690 total counted
7,901 retained iterations of the refits. The requested horizons sum
to 7,903. On mfeat-factors part 0, the 93-round request retained 91.
The publication check stopped on this discrepancy. Corrected the
expected count to 9,789 pilot rounds plus 7,903 requested rounds,
giving 17,692 under the original charging rule. Tests now cover a
shorter saved model. No predictions, gate thresholds, started code
or job results changed. Both decisions also fail with 17,690.

| Single fit vs paid refit | Rounds | Saving | Logloss ratio | W/T/L | Worst ratio | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| H82 fixed at 100 | 11,400 | 35.56% | 1.029651 | 13/7/18 | 1.39745 | Fail |
| H83 other-task median | 8,418 | 52.42% | 1.048578 | 9/0/29 | 2.04653 | Fail |

The largest fixed-budget regression was on KDDCup09_appetency.
Its control stopped after 3, 9 and 8 rounds. The other-task prior
hurt kr-vs-kp most. The latter needed 96, 83 and 93 rounds. Both
shortcuts exceeded 5% harm on seven tasks. Summed observed arm
times including inference were 2,291 s for H82 and 2,157 s for H83,
versus 2,190 s plus 2,074 s for the paid procedure. Reused fits are
charged in full and per-job exports vary, limiting time comparisons.

H84/H85 started after 0b9deb9af5f5525852fbe46fb4f6b5a75a035c9b.
Each host completed its H82 audit, four preflight tests, synthetic
AMLB transport and separate checks against earlier pilot evidence.
Verified 1,550 files per new copy, isolated parent and framework
child paths, no overlay.

| Host | Start UTC | Jobs | Queue PID | Manifest SHA256 |
| --- | --- | ---: | ---: | --- |
| Ruthenium | 16:53:23 | 117 | 152270 | 0fb17545bc78c0486011771fb84dbe6c552dc654044de0d0eed63f17c2221748 |
| Copper | 17:25:19 | 117 | 2427091 | 3fa9d7d15ee1b2a208b4dda6ac0e0712599d31092ef34039092a0dd9e5fb2ecc |
| Dysprosium | 17:19:24 | 108 | 140711 | 78cce2511cf43a2c29f7763379e1e89fa0c6f6ba65edb33e241ec2f89b97a5bf |

## H88 and H89 · prospective 2026-12-22 UTC

H82 and H83 show that a single budget can be costly in either
direction. Evaluate two conditional choices using only exact H78
and H82 TRAIN assessments. H86/H87 remain pending. H84/H85 external
estimates remain unopened. These are exploratory checks on tasks
already used to propose the mechanisms.

* H88 inspects the first 30 validation losses of the H78 pilot.
  If all ten steps from 20 to 30 strictly improve and the cumulative
  reduction over this interval reaches 1%, stop the pilot there
  and request 100 rounds on all development rows. Otherwise continue
  the original pilot and use the original refit horizon.
* H89 skips the pilot entirely only if every class has at least
  1,000 development rows. This uses the first size boundary of
  trial 48 on class support. Then request 100 rounds. Otherwise
  use the paid procedure.

For each rule require complete coverage, at least 10% fewer total
nominal rounds, a pooled TRAIN assessment logloss ratio ≤1.002
against paid refit and no task above 1.02. Weight tasks equally.
Charge 130 and 100 rounds respectively on switches, even when the
original model was cheaper. Report nominal tree counts separately.
Pin all H78 manifests, reconstruct all 114 development partitions
and match pilot budgets and split fingerprints. Extract only counts
and the 30-round prefix for decisions. No training, new thresholds,
external estimates or elapsed-time claims. Two local tests passed,
including prefix length, ties, charging and worst-task rejection.

### H88 and H89 results · 2026-12-22 UTC

Pushed 44472fd7 before reading prefixes. Verified all three H78 pins
and 1,541 entries per stage, reconstructed all 114 partitions, checked
split fingerprints and charged every request including shared fits.
The [Ruthenium](h88-ruthenium.json), [Copper](h88-copper.json) and
[Dysprosium](h88-dysprosium.json) extracts contain only pilot metadata,
development counts and the first 30 validation losses. A separate
implementation confirmed the decisions, budgets and paired log ratios.

| Replay | Switches | Rounds | Saving | Nominal trees | Loss ratio | W/T/L | Worst ratio | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Paid control | 0 | 17,692 | 0% | 90,650 | 1 | — | 1 | Reference |
| H88 progress | 79 | 13,593 | 23.17% | 73,713 | 1.002725 | 13/17/8 | 1.04887 | Fail |
| H89 support | 57 | 13,441 | 24.03% | 79,084 | 1.000053 | 8/25/5 | 1.01008 | Pass |

[H88](h88-summary.json) exceeded 2% harm on cnae-9, jasmine, segment
and vehicle. H89 changed 19 tasks on all three parts each. Its
largest regression was on christine. Nominal tree savings were
12.76% for H89 because a multiclass round builds multiple trees.
This is a post-development replay with no wall-time estimate.

## H90–H92 · prospective 2026-12-22 UTC

[Protocol](h90-support-transfer-plan.json) SHA256
ed10ec7c144442e80372eaf53c873d6e44b8db44e64c62fc9b806c1277d5de4f.
Test H89 on new, larger development portions. Also check the two
quality mechanisms that behaved differently after refitting. Use
all 38 tasks and nine H73 folds other than 3. Within each TRAIN,
take the first split of a five-way shuffled stratified partition
with seed 104890. Reserve one fifth for assessment only. Recompute
all features of each rule on the other four fifths. Apply the usual
FEDOT stopping split within development. No score or label from the
outer test partition enters the hypotheses or their checks.

* H90 uses H89 unchanged. Before fitting, record the development
  class counts and whether the minimum reaches 1,000. If so, charge
  one full-development model at rate 0.1 for 100 rounds. Otherwise
  charge a pilot and its all-development refit. Always measure the
  paid pair for comparison. Reuse an identical refit. Require at
  least 10% fewer nominal rounds, ratio ≤1.002 and no task above
  1.02. Report nominal trees and the sum of observed Pipeline.fit
  calls per procedure. Execution order puts the control first and
  shared cells are charged in full. This does not measure isolated
  end-to-end speed.
* H91 compares H75 refit to constant 0.1 refit on all tasks. Reuse
  controls for identical rates. Check whether the prior sensitivity
  to changing the development size persists.
* H92 adds H81 path smoothing at 20 to the constant rate only on
  the five tasks with at least ten classes. Compare with unsmoothed
  0.1 refit in this group. No other intervention.

For H91 and H92 require a ratio ≤0.99, more wins than losses and
no task above 1.02. All gates require complete respective cohorts.
Use geometric means of paired TRAIN assessment logloss ratios over
folds within task, then equally across tasks. Report effects of
refitting alone, group and fold variation. TRAIN overlaps, so these
are sensitivity checks, with no inference of independence.

Each distinct policy uses the same sampling, leaf limits, model
seed 104732 and 100-round ceiling per fit. Audit recorded decisions,
ordered TRAIN labels against H73, splits, parameters, trees, timings
and assessment probabilities. Export constant 0.1 paid refit to
AMLB and exclude the external scores. One worker and eight threads
per server, 324 s per fit, 3240 s computation, 3600 s AMLB training
and duration, 3900+5 s parent guard. No retries. Start new
support-transfer-20261222 copies only after H86 finishes on that
host and passes process checks. The December 23 08:55 UTC start
cutoff and 10:25 deadline remain. Two local tests passed with three
host-only skips. Require host preflight and synthetic transport.

### H90 preflight correction · 2026-12-22 UTC

The first Ruthenium preflight passed two tests and failed three
synthetic cases before training. The class-support comparison used
a NumPy scalar and returned a NumPy boolean that JSON could not
serialize. Kept the scripts, log and test directories. Converted
the decision to a Python boolean in unstarted copies and added
serialization checks for both sides of the boundary. Four local
tests including summary guards passed, with three host-only skips.
No rule, data, budget or gate changed.

### H84 and H85 · outer results · 2026-12-22 UTC

All 342 jobs finished with 603 new fits and 81 shared assignments.
[Ruthenium](h84-ruthenium.json), [Copper](h84-copper.json) and
[Dysprosium](h84-dysprosium.json) finished at 19:13:43, 20:04:16
and 19:10:15 UTC. No H84 processes remained. No failures, short
refits or retries. Median AMLB time was 31.35 s and maximum 399.1 s
for these jobs using the stored stopping evidence.

Only after all queues finished, verified every paired export and
score against the original H73 metadata, row labels, class order,
pilot horizons, model settings and the saved probability matrices.
Separate checks using differences of logs reproduced all task
ratios and mean binary AUC differences. The stopped comparison
reproduced H73 exactly to reported precision.

[Descriptive summary](h84-summary.json) for the nine other folds of
38 explored tasks. The first model in each row is the numerator.
Lower logloss ratios and positive AUC differences favor that model.
Counts use all-task logloss, aggregated across folds per task.

| Comparison | Ratio | W/T/L | Winning folds | Multiclass ratio | Binary Δ AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| H84 refit vs stopped, rate 0.1 | 0.963076 | 36/0/2 | 9/9 | 0.941629 | +0.002678 |
| H84 refit vs stopped, trial 48 | 0.966214 | 34/0/4 | 8/9 | 0.945824 | +0.002283 |
| H85 trial 48 vs 0.1, both refitted | 0.993606 | 15/9/14 | 6/9 | 0.997528 | +0.000473 |
| Refitted trial 48 vs stopped 0.1 | 0.956918 | 31/0/7 | 8/9 | 0.939301 | +0.003151 |

At 0.1 refitting improved all 16 multiclass tasks and 20 of the 22
binary tasks. Australian and blood-transfusion regressed by 2.60%
and 1.94%. The relative effect of refitting under trial 48 divided
by that under 0.1 was 1.003258. H85 had median ratio 1.0, with
ratios from 0.80650 on jungle_chess_2pcs_raw_endgame_complete to
1.37056 on Shuttle. The combined comparison had a 1.01689 ratio
on fold 2 and ratios below 1 on all other folds.

Summed nominal rounds including pilots rose from 29,951 to 54,709
at 0.1 and from 29,489 to 52,621 under trial 48. Corresponding arm
times including prediction were 7,879 to 15,072 s and 7,815 to
14,439 s. These sums charge shared fits to each strategy. They
exclude parent overhead. The [comparison](h84-refit-effects.html)
describes single-node experiments. No full-search, independent-task,
default-promotion or speed conclusion follows. None of the external
outcomes fed model choices.

H86/H87 started after 03403166105af9668b8e3f65267bfd33afdd0e82.
All three hosts checked the H84 terminal state and pins before
running three synthetic tests, transport and a separate paired audit.
Each new stage verified 1,551 files. Observed the isolated parent
and child paths without an overlay.

| Host | Start UTC | Jobs | Queue PID | Manifest SHA256 |
| --- | --- | ---: | ---: | --- |
| Ruthenium | 19:21:51 | 3 | 167173 | d96379de28a56460d3458473f321848d46c7988f1c46ce4b0939794fda54f95a |
| Copper | 20:11:19 | 3 | 2480953 | af36f5050ccf06bf010fdb0310dd3107be0190195d39c8e51cbde16a492967ba |
| Dysprosium | 19:21:29 | 9 | 155882 | 0646ea9055400dc0ed907ce499754d6d4c4486118b0b90f1713c9741e6d1d783 |

### H86 and H87 results and H90 launch · 2026-12-22 UTC

All 15 jobs with 54 new fits completed on [Ruthenium](h86-ruthenium.json),
[Copper](h86-copper.json) and [Dysprosium](h86-dysprosium.json) at
19:41:35, 20:16:34 and 20:06:58 UTC respectively. No workers
remained. All 1,551 entries per stage, H78/H80 references, splits,
trees, parameters and probability evidence passed the separate
audits. Median AMLB time was 90.2 s, maximum 775.9 s. Recomputed
all ratios using differences of logs after pooling assessment rows.

[TRAIN results](h86-summary.json) for the five high-class tasks.

| Comparison | Stopped ratio | Refit ratio | Refit W/T/L | Largest refit ratio |
| --- | ---: | ---: | ---: | ---: |
| H86 joint vs H81 smoothing | 0.980811 | 0.981006 | 5/0/0 | 0.996443 |
| H86 joint vs H80 bound | 0.992184 | 0.978453 | 5/0/0 | 0.998551 |
| H86 joint vs H75 baseline | 0.971497 | 0.964437 | 5/0/0 | 0.996312 |
| H87 trial 48 vs 0.1 with both safeguards | 1.019177 | 1.021451 | 0/0/4 | 1.036679 |

H86 passed both comparisons on the same development tasks. H87
failed on each changed task. The rate change on Robert had the
largest regression. Each procedure used its own pilot horizon,
so the contribution of the changed horizon is unresolved.

H90–H92 started after ba815499f61b898a8565d9f5ef3ef240f4ee149e.
Each host verified H86, passed all five tests, synthetic transport
and a separate audit. Each new copy verified 1,551 entries. Active
parent and child paths matched the isolated copies without overlays.

| Host | Start UTC | Jobs | Queue PID | Manifest SHA256 |
| --- | --- | ---: | ---: | --- |
| Ruthenium | 19:48:38 | 117 | 169060 | 75292e4aee83f0b18c478961940c5f9d04c76a7595d9b293f81ddb037426812a |
| Copper | 20:19:26 | 117 | 2484471 | 7500d35e738f56d9c1dbf69501867e0f4a3faf3000362e1d21bc1b0f22bcf14a |
| Dysprosium | 20:11:41 | 108 | 158678 | 5c9efa867c7e90c46432961a74fd44d842ffb46f2166b98f2638db8f4ae0a225 |

## H93 and H94 · prospective 2026-12-22 UTC

The five H86 tasks all favored the combination of path smoothing
and bounded updates. H87 provided no support for changing the
learning rate on this cohort. Test the combination at 0.1 on
the larger H90 development sets, separating the contribution
of its own stopping horizon from the effect of the leaf changes.

[Plan](h93-matched-horizon-plan.json) SHA256
500a2a700c29b139875f221b35f5844545dfd48a13505625c855f16d3012829e.
Use the same five tasks and all nine H90 folds, including all
45 development and assessment partitions. No H90 results were
used in this design.

* H93 sets max_delta_step=1 and path_smooth=20, fits a pilot and
  refits all development rows at its retained iteration count.
  Require a geometric ratio ≤0.99 against both H90 plain 0.1
  and H92 smoothing after refit, more wins than losses in both
  comparisons and no task above 1.02 in either.
* H94 holds the requested iteration count fixed at the actual
  H90 control horizon. Compare both safeguards at that horizon
  with the plain H90 control refit at the same horizon. Apply
  the same quality, win and worst-task requirements. Share the
  H93 refit if horizons coincide. Describe H93 versus H94
  separately to measure the effect of changing the horizon.

Require all 45 pairs, geometric means over folds then tasks,
and verify partitions, ordered labels, fitted row fingerprints,
tree counts, leaf limits and assessment probabilities. Keep the
original H90 pilot and smoother as controls. Use the H93 refit
for the mandatory export and exclude external estimates. No new
boosting ceilings. Use fresh matched-horizon-20261222 copies after
H90 finishes on each host. One worker, eight threads, 324 s per
fit, 3240 s computation, 3600 s AMLB training and duration, 3900+5 s
parent guard. No retries or launches after the December 23 08:55 UTC
cutoff. Two local tests passed with one host-only skip. Require
host preflight and independent synthetic transport checks.

### H90–H92 results and H93 launch · 2026-12-23 UTC

All 342 jobs with 1,383 real fits completed on [Ruthenium](h90-ruthenium.json),
[Copper](h90-copper.json) and [Dysprosium](h90-dysprosium.json).
Dysprosium finished on December 22 at 23:54:09 UTC. Ruthenium and
Copper finished on December 23 at 00:29:03 and 01:11:06. All workers
exited. Median AMLB time was 47.15 s, maximum 805.8 s. Separate
audits verified 1,551 entries per stage, original H73 TRAIN label
order, split membership, decisions, models, timings and predictions.
A second calculation reproduced task ratios, charged rounds, nominal
tree counts and elapsed fit times.

[TRAIN assessment](h90-summary.json) uses the geometric mean across
nine folds per task, then across tasks. Counts denote wins, ties
and losses. The rightmost column is the highest task ratio.

| Comparison | Ratio | W/T/L | Winning folds | Worst ratio |
| --- | ---: | ---: | ---: | ---: |
| H90 support rule vs paid 0.1 refit | 0.997473 | 12/20/6 | 9/9 | 1.021875 |
| H91 capped H75 refit vs 0.1 refit | 0.991539 | 12/11/15 | 8/9 | 1.203835 |
| H92 smooth vs plain refit, ≥10 classes | 0.986990 | 5/0/0 | 9/9 | 0.999538 |
| Plain 0.1 refit vs stopped | 0.965974 | 34/0/4 | 9/9 | 1.110421 |

H90 failed the 2% harm check on jasmine. It omitted 198 pilots,
reducing nominal rounds from 53,375 to 38,552 (27.77%) and nominal
trees from 269,883 to 234,106 (13.26%). Summed observed Pipeline.fit
times fell from 11,208.39 to 7,660.38 s (31.65%). These are charged
calls from the same diagnostic with control first, no parent,
prediction or serialization time. Individual workloads can cost more.

H91 failed its aggregate, win and worst-task checks. The binary
ratio was 1.00642 and multiclass ratio 0.97144. The two largest
regressions were APSFailure (+20.38%) and KDDCup09_appetency
(+8.28%). H92 passed on all five tasks. The plain refit benefit
again held on average but segment regressed 11.04%.

H93/H94 started after 6cdda31c918f514b09592e58db1d0e2884b5e6fb.
Each host completed its H90 audit before running three tests,
synthetic AMLB transport and a separate matched-horizon audit.
Verified all 1,559 pinned entries and the active parent and child
paths without overlays.

| Host | Start UTC | Jobs | Queue PID | Manifest SHA256 |
| --- | --- | ---: | ---: | --- |
| Ruthenium | 00:37:39 | 9 | 187616 | 7e9dc837cbd785a02165edc456b289f313a35b4c840ef095bf92a4188bfccd63 |
| Copper | 01:25:07 | 9 | 2573573 | 878aa6456c3b561b6cc09f7b7a80acf6480d809fe409a1f54aabe78678ec9c49 |
| Dysprosium | 00:10:39 | 27 | 177141 | 6bd9ea8a0fea8a9e4b87c0ca90628306d0caf5af05b53fddf4368353a5040318 |

## H95 · prospective replay 2026-12-23 UTC

On jasmine, 1,073 examples of the minority class in the first H90
development portion pass the 1,000-row check. An 85% row sample
contains only about 912 such examples in expectation. Count expected
support per tree by multiplying the smallest development class
count by 0.85. Keep the 1,000 threshold and H90 decision unchanged
otherwise. This can only withdraw skips. Every required fit is in
the audited H90 evidence. No threshold scan or new training.

Check all 342 pairs using the H90 protocol. Require at least 10%
fewer nominal rounds, ratio ≤1.002 and no task above 1.02. Report
charged timings and nominal tree counts separately. This proposal
uses H90 outcomes for development, so success requires a new
replication before drawing a conclusion. One boundary test passed.

### H95 exploratory result and accounting check · 2026-12-23 UTC

The [initial replay](h95-summary.json) after 68b15a5b returned false.
Its implementation compared the worst single fold with the 2%
task limit. The registered check uses the geometric ratio per task
over the nine folds. Corrected the aggregation in the publication
script, added a regression test and retained the original report.
An independent calculation confirmed the ratios and costs. No
model, prediction, threshold or switch changed.

[Task-level replay](h95-task-summary.json) passed on these development
data. Worst single fold +2.67% and worst aggregate task +1.77% were
both on christine. The rule withdrew 27 skips across jasmine, kr-vs-kp
and phoneme, leaving 171. The logloss ratio was 0.999036 with 10 wins,
23 ties and 5 losses. The nominal rounds fell 24.43%, nominal trees
12.60% and charged fit time 31.49%. This was a retrospective test.

## H96–H98 · prospective 2026-12-23 UTC

Use the second part of the H90 stratified partition within each of
the 342 TRAIN sets. Assessment rows must be disjoint from the H90
assessment within the same task and fold. Development rows overlap,
including earlier assessment rows, and tasks are familiar. Model seed
104732, split seed 104890, 85% sampling, rate 0.1, leaf limits,
patience and maximum 100 rounds per fit stay fixed.
[Protocol](h96-policy-first-plan.json) SHA256
b61f491394fd9d7621d51ebcbe93324e648967445917ad714b9a348a26c4abf2.

* H96 evaluates the H95 expected support rule unchanged against
  the paid plain model. With at least 1,000 expected examples per
  class at 85% sampling, use one 100-round fit. Otherwise keep
  the pilot plus refit.
* H97 asks whether H86 safeguards transfer to a different source
  of low class support. H91's two largest regressions were on
  binary tasks with fewer than one minority observation expected
  in a random group of 20, the minimum leaf size. On binary tasks
  below 5% minority share, compare max_delta_step=1 plus
  path_smooth=20 to plain, both with own pilot and refit at 0.1.
  Require all 18 pairs, both tasks improved and ratio ≤0.99.
  This is an exploratory cohort of only two tasks.
* H98 uses H86 with its own horizon on tasks with at least ten
  classes and H96 elsewhere. H97 is evaluated separately. This
  integration is based on H86, before the H93/H94 comparison.
  Compare with the plain paid procedure across all 38 tasks.
  Also report its difference from H96 and results by class group.

H96 and H98 each require all 342 pairs, ratio ≤1.002, no task
above 1.02, and at least 10% fewer nominal rounds and 10% less
summed Pipeline.fit time. Use geometric means over folds first,
then over tasks. Charge shared cells fully. Report the worst
single fold separately. A task may regress within the 2% limit.
Do not use external scores or labels.

Execute H98 first in each job, write its predictions before any
additional comparison fit, then evaluate missing arms only. Verify
the recorded call order, decisions, horizon reuse, serialized
boosters, labels, splits, class probabilities and times. The chosen
procedure absorbs first-call overhead. These times concern individual
fits in a paired diagnostic. Keep the 324/3240/3600 s limits and
3900+5 s parent guard. One worker and eight threads per host in new
policy-first-20261223 copies, only after H93 completes there. Stop
new admissions by 08:55 UTC with the deadline at 10:25. No retries
or extensions. Two local tests passed with three host-only skips.
Require synthetic training, transport and audit before admission.

### H93 and H94 results · 2026-12-23 UTC

All 45 jobs passed. [Ruthenium](h93-ruthenium.json), [Copper](h93-copper.json)
and [Dysprosium](h93-dysprosium.json) finished at 01:36:33, 01:40:11
and 02:15:44 UTC. All workers exited. Independent checks verified
1,559 files per host, matched H90 data and models, leaf bounds and
all TRAIN assessment probabilities. Seven equal horizons shared
the refit, giving 128 actual fits. Median AMLB time was 93.2 s and
maximum 712.3 s. Independent calculations reproduced the task ratios.

[TRAIN results](h93-summary.json) on the five high-class tasks.

| Comparison | Ratio | W/T/L | Winning folds | Worst ratio |
| --- | ---: | ---: | ---: | ---: |
| H93 own horizon vs plain | 0.976186 | 5/0/0 | 9/9 | 0.99837 |
| H93 own horizon vs smooth | 0.989054 | 4/0/1 | 8/9 | 1.01095 |
| H94 matched horizon vs plain | 0.985261 | 5/0/0 | 8/9 | 0.99855 |
| H93 own vs H94 matched horizon | 0.990789 | 5/0/0 | 9/9 | 0.99982 |

Both hypotheses passed. Holding the requested horizon fixed still
reduced loss by 1.47%. Using the safeguarded pilot's own horizon
reduced it by another 0.92% relative to the matched count. Versus
smoothing alone, the sole regression was on mfeat-factors.
These comparisons use overlapping TRAIN partitions on five tasks.

H96–H98 started after 68c60942e95ed3e6443e3b2d1a7b443618f2e48a.
All hosts completed their H93 audits before passing five tests,
synthetic AMLB transport and a separate decision and timing audit.
Verified 1,559 entries per new copy, with expected isolated paths
in the real parent and child processes and no overlay.

| Host | Start UTC | Jobs | Queue PID | Manifest SHA256 |
| --- | --- | ---: | ---: | --- |
| Ruthenium | 01:44:43 | 117 | 190713 | 3f80ae51a7665e2cc3e201089c3bd3421a142e874620b5766c6673a597417842 |
| Copper | 01:45:14 | 117 | 2580551 | 7b183419431e12e8e4b8da8f2614c2f229c603e73120cb1af71c4be7765692ec |
| Dysprosium | 02:34:16 | 108 | 183759 | 4bfa63d75f6666264bce2d77624479c76bb19c74ae57ee5d5d445b178f404158 |

## H99 and H100 · prospective 2026-12-23 UTC

H93 and H94 support both leaf interventions on the five high-class
tasks. Measure the external behavior of the already specified H98
procedure on all TRAIN rows of each H73 fold. This is a fixed
descriptive transfer check. No H96–H98 results, TEST scores or
external labels enter routing or model choices.

[Plan](h99-full-policy-transfer-plan.json) SHA256
4c0278d9f88b8ceb9ccbdaf4b83d957edddc7fa87984bd390eb430ae2750270d.
Reconstructed class support from H73 TRAIN labels and the actual
pilot horizon after checking all 1,533 pinned files per host.

* H99 uses path_smooth=20 and max_delta_step=1 on the 45 cases
  with at least ten classes, rate 0.1, own pilot and full refit.
  Compare against the matched H84 plain refit.
* H100 covers 342 pairs including H99. On other tasks apply H95,
  using one fit for 100 rounds when the smallest expected class
  count at 85% sampling reaches 1,000. Otherwise use the H84 paid
  plain procedure. Report the 198 eligible cases separately.

Reuse the 99 unchanged paid cases and 85 H84 refits already requested
at 100 rounds. Train only the missing 113 fixed models plus the
45 pilot and refit pairs. This gives 158 new jobs and 203 fits.
The charged rounds include shared models and pilots when required.
On each host schedule H99 before the remaining fixed fits. Require
all prescribed pairs for a complete comparison. Verify H73 and H84
pins and evidence, class order, labels, full-row fingerprints,
tree parameters, bounds, probabilities, AMLB exports and budgets.
After all queues finish, report external sklearn logloss ratios
aggregated over folds then tasks, binary mean AUC differences,
multiclass results and task variation. No external selection,
threshold tuning, generalization claims or default changes.

Use fresh full-policy-transfer-20261223 copies after H96 on the
host. Keep 8 threads, one worker, 324 s per fit, 3240 s computation,
3600 s AMLB training and duration, 3900+5 s parent guard. No new
job after 08:55 UTC. Stop with incomplete coverage if needed.
Two local tests passed with two host-only skips. Require preflight
and independent synthetic transport checks.

### H96–H98 results and H99–H100 starts · 2026-12-23 UTC

All 342 jobs finished successfully. [Ruthenium](h96-ruthenium.json),
[Copper](h96-copper.json) and [Dysprosium](h96-dysprosium.json)
finished at 05:38:04, 05:00:08 and 05:51:09 UTC. Workers exited.
Read-only verification covered 1,559 pinned files per host, TRAIN
splits, routing, execution order, horizons, model files, predictions
and costs. There were 909 fits and 72 shared cells. Median AMLB
duration was 38.1 s and maximum was 839.1 s. The assessment rows
differ from H90 within each fold. Development samples overlap.

[TRAIN results](h96-summary.json) relative to a paid plain 0.1
pilot and refit. Independent aggregation reproduced the task ratios
and cost totals. All three prospective gates passed.

| Procedure | Pairs | Logloss ratio | Task W/T/L | Rounds | Nominal trees | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain control | 342 | 1 | — | 54,096 | 267,037 | 11,466.9 |
| H96 skip pilot on sufficient support | 342 | 1.000107 | 11/23/4 | 40,666 | 233,137 | 7,244.7 |
| H98 joint for ≥10 classes, H96 elsewhere | 342 | 0.996581 | 16/19/3 | 41,931 | 281,967 | 9,249.8 |
| Rare binary control | 18 | 1 | — | 1,648 | 1,648 | 318.0 |
| H97 joint for rare binary | 18 | 0.938950 | 2/0/0 | 2,296 | 2,296 | 339.2 |

H96 skipped 171 pilots, cutting rounds by 24.83% and summed fit
time by 36.82%. H98 reduced rounds by 22.49% and summed fit time
by 19.33% while increasing nominal tree count by 5.59%. On the five
high-class tasks, H98 improved all five, with ratio 0.973835 and
26.60% more fit time. Across all tasks, H98 improved every fold
aggregate. Median task ratio was 1 for both H96 and H98. Their
worst task was christine at +1.05%. The worst individual pair was
+1.86% for H96 and +7.11% for H98 (mfeat-factors fold 7). The 2%
gate applies to task means. Cost sums cover Pipeline.fit only.

H97 decreased loss by 11.47% on APSFailure and 0.42% on
KDDCup09_appetency. The largest single increase was 0.72%.
Fit cost rose by 6.67%. The cohort contains only those two tasks.
H97 remains separate from H98 and the external check.

H99 and H100 started after b78507b6f04278bd34ad7dbeca48fe9eb634825c
and completion of H96 on each host. Each new copy passed four tests,
synthetic AMLB transport and an independent synthetic audit. Verified
1,561 entries, expected parent and child import paths and no overlay.

| Host | Start UTC | Jobs | Queue PID | Manifest SHA256 |
| --- | --- | ---: | ---: | --- |
| Ruthenium | 05:44:14 | 55 | 207171 | 8de24d2621bbf9784ffdf3a1ff6e12c49632fd706108106cfd948eddb4aeaa12 |
| Copper | 05:12:53 | 49 | 2644586 | c3340e5f08f4e44697f94e6cf18993715b1d140a88aff4cb626f3b0aa0b56506 |
| Dysprosium | 05:58:00 | 54 | 201393 | dfa872483d7ea7e00ec36779930dde79640aa6cb033fa66b6859a4cc00ac38a8 |

## H101 and H102 · prospective 2026-12-23 UTC

H97 spent 39.32% more rounds on two rare binary tasks and the
effect differed substantially by task. Check whether the loss
benefit persists on the other TRAIN assessment part and whether
it requires a different stopping horizon. Use APSFailure and
KDDCup09_appetency only, nine H73 folds each. Verify minority share
below 5% on development rows and disjoint H97 assessment indices
within each fold. Reuse the H90 part 0 plain pilot and refit.
These tasks, controls and overlapping development rows have already
been explored. This is a conditional check on two named tasks.

[Plan](h101-rare-horizon-plan.json) SHA256
8fec5cf5d40426c4add8374343050f4a827548448381e13a1635b007fd22fa3f.
Use the frozen H93 implementation for both interventions, with
learning rate 0.1, max_delta_step=1 and path_smooth=20.

* H101 takes the joint pilot's own horizon for its refit.
* H102 requests the plain pilot's horizon for a joint fit. Reuse
  H101 when horizons coincide. Report retained counts separately.

For each require 18 valid comparisons against the plain refit,
both tasks improved and a geometric mean TRAIN logloss ratio ≤0.99.
Aggregate within task first. Also compare H101 to H102 and report
class-conditional logloss, minority average precision and AUC for
interpretation only. No external metrics enter this analysis.

Ruthenium only, after its H99 queue exits. Use a fresh copy, one
worker, eight threads, 324 s per fit, 3240 s computation, 3600 s
AMLB and 3900+5 s guard. No new job after 08:55 UTC and no retries.
Require a synthetic rare binary fit, transport and audit before
launch. Four local checks passed with one host-only skip.

## H103 and H104 · prospective TRAIN replay 2026-12-23 UTC

H79 and H91 found size-dependent rate decisions unreliable after
refit. A local validation comparison might detect harmful changes
before refitting. Use only actual H78 and H90 stopping curves at
the retained round and the corresponding paid refit outcomes.
The stopping rows and the TRAIN assessment rows are disjoint.
The panels have been explored. No interpolation or new training.

* H103 pays for a plain 0.1 pilot and the distinct H75 proposal
  when available. Choose the smaller stopping validation logloss,
  keep plain on a tie, and charge one refit for the selected rate.
* H104 starts with plain. Only try a faster proposal if the plain
  model retained all 100 rounds. Only try a slower one when it
  retained fewer. Then apply the same comparison. This tests a
  directional prediction from the observed stopping point.

Primary panel is H90 with all 342 pairs. Require ratio ≤0.99
against paid plain refit, more wins than losses, no task above
1.02 and for H104 strictly fewer charged rounds than H103. Use
geometric means over folds then tasks. Separately report the H78
sensitivity check on smaller samples, pooling the three assessment
parts per task by row count. Count paid pilots even when rejected,
and charge requested rounds for the selected refit. Verify source
manifests, split identities, rate assignments, budgets and complete
coverage. Keep the decision function separate from TRAIN assessment
outcomes. No external scores or time claims. Three tests passed.

### H103 and H104 results · 2026-12-23 UTC

Pushed c2ce215a132fff2ff253985c7f8eeb0cbb82396c before extracting
the stopping signals. [Ruthenium](h103-ruthenium.json), [Copper](h103-copper.json)
and [Dysprosium](h103-dysprosium.json) checks covered all pinned H78
and H90 files and all 456 partitions. The first long stdout record
failed JSON parsing. Transferred the read-only extracts compressed
and excluded a host login warning from decoding. No model was rerun.
Independent aggregation reproduced every choice, task ratio and cost.

[TRAIN results](h103-summary.json) for one selected refit versus
the plain refit. W/T/L counts tasks. Choices show the number of
adaptive selections and how many subsequently improved assessment
loss. No assessment rows entered the decisions.

| Panel | Rule | Extra pilots | Choices / improved | Ratio | W/T/L | Rounds | Nominal trees |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H90 | Plain | 0 | — | 1 | — | 53,375 | 269,883 |
| H90 | H103 | 243 | 92 / 68 | 0.983935 | 10/20/8 | 73,410 | 408,035 |
| H90 | H104 | 133 | 80 / 66 | 0.983797 | 10/24/4 | 65,139 | 384,280 |
| H78 | Plain | 0 | — | 1 | — | 17,692 | 90,650 |
| H78 | H103 | 75 | 32 / 23 | 0.988248 | 10/21/7 | 23,865 | 108,973 |
| H78 | H104 | 38 | 28 / 23 | 0.987875 | 10/25/3 | 21,183 | 101,333 |

Both gates passed. On H90 both improved the nine aggregate folds.
H104 cut 11.27% of H103 rounds while costing 22.04% more rounds
and 42.39% more nominal trees than plain. Its worst task was
Australian at +0.27%. On the H78 sensitivity panel it was cnae-9
at +0.75%. As a further sensitivity check, dropping the same three
tasks as in H73 leaves an H104 ratio of 0.992449 on H90 and
0.991874 on H78. Gains concentrate on a few explored tasks.

## H105 and H106 · prospective replays 2026-12-23 UTC

H104 improved TRAIN assessment loss at an additional cost. Test
whether allocating extra pilots to the cases that still require a
pilot under H98 can retain a one-percent gain below the original
round budget.

* H105 uses H93 joint with its own horizon for ten or more classes,
  the H95 single 100-round fit if expected support reaches 1,000
  elsewhere, and H104 on the remainder. Require all 342 H90 cases,
  ratio ≤0.99 against plain paid refit, more wins than losses, no
  task ratio above 1.02 and fewer total rounds than plain. Report
  nominal trees and the marginal effect against H98 on part 0.
  Two local checks passed. This uses explored TRAIN evidence.
* H106 checks the transfer of H104 alone with the H73 paid pilots
  and H84 refits on full TRAIN. Freeze the choices using stopping
  validation logloss at the retained iteration, applying the H75
  class cap. Cross-check choices using the H73 validation predictions.
  Use the H84 matched refits for a descriptive comparison against
  constant 0.1 and trial 48. Include H105 separately only if its
  TRAIN gate passes and the H99 panel is complete. Wait for all
  H99 queues before comparing external scores. No quality gate,
  optimization or selection using the external outcomes.

Both use fold geometric means then equal task weights, with
binary mean AUC differences reported separately for external
scores. Charge all pilots used in each procedure. No new fits.

### H105 result and H106 choices · 2026-12-23 UTC

Pushed cad52865558a128d435308bbbcce0e31f781cd57 before evaluation.
[H105](h105-summary.json) failed the 1% improvement gate. All 342
TRAIN pairs gave ratio 0.995561, 17/14/7, worst task christine
at +1.77%. The marginal ratio against the H98 procedure on part 0
was 0.999667. H105 used 45 joint pairs, 162 single fits and 135
plain-first decisions, with 51 extra pilots and 24 adaptive choices.
Of the original 80 H104 changes, 47 fell into the one-fit group and
nine into the joint group. Relative to plain, rounds decreased
14.04% (45,879 vs 53,375), nominal trees increased 12.22%
(302,861 vs 269,883). Independent checks confirmed all decisions,
task ratios and costs. H105 receives no external comparison.

H106 passed both local checks. Verified each H73 manifest and
1,533 entries before extracting TRAIN stopping signals from
[Ruthenium](h106-ruthenium.json), [Copper](h106-copper.json) and
[Dysprosium](h106-dysprosium.json). All [342 choices](h106-choices.json)
matched an independent calculation using H73 validation predictions.
H106 charged 171 second pilots and selected 115 changes, with 70,098
rounds and 305,608 nominal trees against 54,709 and 265,290 for plain.
External aggregation remains pending.

## H107 and H108 · prospective TRAIN replays 2026-12-23 UTC

H104 charged a second pilot in 133 cases. H105 dropped most rate
changes. Test a one-pilot rate choice before fitting, using evidence
from other tasks. Hold out the entire destination task across all
folds and partitions before reading donor losses. Use H78 donors
for the 342 H90 targets. Reverse panels for a sensitivity check on
114 H78 cases. Only the two measured H75 and plain actions are
available. No new fits or tuning of the similarity rule.

For each distinct H75 proposal rate, give each donor task one vote.
Use its median log ratio of adaptive to plain TRAIN assessment
refit loss and coordinate medians of log2 development rows per leaf,
log2 minority rows per leaf and log2 class count. Use the configured
leaf cap. For H107 take the three nearest tasks by Euclidean
distance, breaking ties by task name. For H108 include all donors
at that rate. Use adaptive only if the median donor log ratio is
negative. With fewer than three donors or identical rates, use plain.

Charge the selected pilot and refit in full. Donor outcomes come
from historical runs. Report acquisition costs separately from
rounds at decision time. Require complete H90 coverage, ratio ≤0.99
against paid plain, more task wins than losses, no task above 1.02
and no increase in rounds. Use the H103 aggregation. The original
rate menu and method design used these explored datasets. Holding a
task out of the donor set cannot establish independent generalization.
Three tests passed, including repeated donor rows and self-exclusion.

### H107 and H108 results · 2026-12-23 UTC

Pushed 2c6bd28567451378a7f03d55084a8215df296b04 before scoring.
The first local output exceeded the capture limit. Increased the
capture size for the read-only [summary](h107-summary.json).
Independent calculations confirmed donor sets, exclusions, decisions,
task ratios and charged rounds for all target cases.

| Target | Donor rule | Adaptive choices | Ratio | W/T/L | Rounds | Worst ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| H90 | H107 nearest three | 108 | 0.998665 | 5/26/7 | 52,135 | 1.08279 |
| H90 | H108 rate group | 126 | 1.001455 | 7/24/7 | 53,945 | 1.08279 |
| H78 | H107 nearest three | 34 | 0.999507 | 5/26/7 | 17,341 | 1.02510 |
| H78 | H108 rate group | 30 | 1.001752 | 5/28/5 | 18,230 | 1.13452 |

Both failed. H107 saved 2.32% of H90 rounds but improved loss by
only 0.13%. Both hurt KDDCup09_appetency by 8.28%. Training evidence
for the H78 donor panel originally required 378 distinct pilot and
refit calls and 28,446 rounds, and H90 required 1,170 such calls
and 88,604 rounds. Those historical totals cover both rate arms
across the source panels. No new fits were made. Neither heuristic
has evidence for replacing the paid comparison.

### H101 and H102 launch · 2026-12-23 UTC

After the prospective commit f489e496fac0bffbffec14adf31cc4004c28db4b
and the Ruthenium H99 queue exit at 07:08:05, the new copy passed
five tests, including a synthetic rare binary fit, followed by
AMLB transport and independent synthetic audit. Verified 1,566
files and all 18 reference pairs before launch. The queue started
at 07:13:58 UTC, PID 216483, with the expected isolated paths in
the parent and child and no overlay. Manifest SHA256
1bb6a81aaae564f91a735fec96e7ba9560ce72e81b6f9b7c1cb77826f4c3637a.

### H101 and H102 results · 2026-12-23 UTC

[Ruthenium](h101-ruthenium.json) finished all 18 jobs at 07:34:48.
No process remained. Verified 1,566 pinned files, both source
manifests, split disjointness and identities, boosters, ordered
probabilities and budgets. All 54 new fits were distinct. Median
AMLB duration was 58.65 s and maximum was 78.1 s. Independent
aggregation reproduced the [TRAIN comparisons](h101-summary.json).

| Intervention vs plain | APSFailure | KDDCup09_appetency | Overall | Gate |
| --- | ---: | ---: | ---: | --- |
| H101 own horizon | 0.872132 | 0.997206 | 0.932574 | Pass |
| H102 plain horizon | 1.195143 | 1.019121 | 1.103628 | Fail |

H101 won 9/9 and 5/9 folds respectively. The joint pilot retained
more rounds in every pair. H101 used 1,362 pilot rounds and 959
refit rounds. Plain used 1,015 and 475. H102 used the same 475
refit rounds as plain. All requested refit counts were retained.

H101 changed minority-class conditional logloss by −7.83% on
APSFailure and +10.60% on KDDCup09_appetency. Majority-class ratios
were 0.73362 and 0.61124. Minority average precision increased by
0.02595 and 0.00087, and AUC by 0.00064 and 0.00132. H102 raised
minority loss on both. Aggregate improvement on KDDCup09_appetency
therefore masks worse probability estimates on its rare examples.
Keep the two-task scope and the cost of each pilot explicit.

## H109 · prospective 2026-12-23 UTC

H101 used more trees than plain in all 18 cases. H102 showed that
the safeguards alone were harmful at the earlier stopping point.
Complete the two-by-two comparison on those same TRAIN rows with
the one missing action per case. Train plain at the exact H101
pilot horizon. No H90 or H101 model is repeated. The H101 pilot
is charged in full when interpreting this procedure.

[Plan](h109-plain-horizon-plan.json) SHA256
e3cebf69cc9108d2c11f464228168caf7781a5f3162e85078bd134302c12654d.
Require 18 valid comparisons against the paid plain H90 refit,
both tasks improved and a geometric mean TRAIN logloss ratio
≤0.99 over folds then tasks. Separately compare H101 to H109
at identical requested horizons, report the ratio of joint vs
plain effects across horizons and check actual retained rounds.
Include class-conditional logloss, minority AP and AUC. No external
scores enter any decision or report for this stage.

Use one fresh Ruthenium copy after H101 exit, one worker, eight
threads, 100 rounds maximum, 324 s per fit, 3240 s computation,
3600 s AMLB and 3900+5 s parent guard. Keep the 08:55 UTC cutoff
and 10:25 deadline. No retries. Two local checks passed with one
host-only skip. Require synthetic fit, transport and audit.

H109 started on Ruthenium at 07:42:17 UTC, PID 220439 after
bff908de697ce588cb90d742add44f4712269f02. Three tests, AMLB
transport and an independent synthetic audit passed. Verified
all 1,574 pinned entries, the 18 source horizons and the active
parent and child import paths without an overlay. Manifest SHA256
7bf07fcf9539a1e10787574bfdc76712c99da550bd0b9368f6578fd7b94c8b0c.

### H109 results · 2026-12-23 UTC

[Ruthenium](h109-ruthenium.json) finished all 18 jobs at 07:56:08.
Workers exited. Verified the 1,574 files and H101 references before
the separate audit. Median AMLB time was 36.5 s, maximum 50.6 s.
All 959 requested rounds were retained. Independent calculations
reproduced the interactions, task ratios and class diagnostics.

[H109](h109-summary.json) failed. Longer plain training increased
TRAIN assessment logloss by 4.42%, with ratios 1.06226 on APSFailure
and 1.02639 on KDDCup09_appetency. The majority-class ratio was
0.78978 and the minority-class ratio was 1.12304. Minority average
precision changed by +0.00835 and AUC by −0.00328. At these same
longer horizons H101 beat H109 on both tasks, with ratios 0.82101
and 0.97157. The ratio of the joint vs plain effects at the longer
and shorter horizons was 0.80926. H109 charges the H101 pilot
plus its own refit, 2,321 total rounds. The evidence supports an
interaction between the horizon and the leaf settings.

### H99 and H100 · descriptive external results · 2026-12-23 UTC

All 158 new jobs finished without failures. [Ruthenium](h99-ruthenium.json),
[Copper](h99-copper.json) and [Dysprosium](h99-dysprosium.json)
finished at 07:08:05, 06:05:36 and 07:47:02 UTC respectively.
All workers exited. Verified 1,561 entries per host, H73 and H84
references, data, splits, trees, probabilities, export CSVs and
budget evidence after all queues finished. There were 203 new fits
and no shortened refits. Median AMLB duration was 31.7 s, maximum
524.5 s. The remaining 184 assignments reused 99 unchanged paid
cases and 85 identical 100-round refits.

[Descriptive comparison](h99-summary.json) against paid plain 0.1
refit. Logloss ratios weight tasks equally. Independent calculations
reproduced each task ratio and the binary mean AUC differences.

| Full TRAIN policy | Pairs | Ratio | W/T/L | Winning folds | Multiclass ratio | Binary Δ AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H99, ≥10 classes | 45 | 0.972481 | 5/0/0 | 8/9 | 0.972481 | — |
| Single-fit eligible | 198 | 1.002486 | 12/5/5 | 0/9 | 1.000004 | −0.000336 |
| H100, all tasks | 342 | 0.997769 | 17/16/5 | 6/9 | 0.991319 | −0.000260 |

H99 improved all five task aggregates, from 1.01% on Volkert to
5.28% on Helena. It used 8,161 vs 7,643 rounds, 186,010 vs
145,550 nominal trees and 7,696 vs 6,116 summed arm seconds.
H100's worst regression was +5.39% on APSFailure. Its binary
logloss ratio was 1.002486. Overall it used 39,819 vs 54,709
rounds (−27.22%), 275,732 vs 265,290 nominal trees (+3.94%)
and 12,551 vs 15,072 summed arm seconds (−16.73%). These times
include prediction and exclude parent overhead. Historical calls
and shared fits are fully charged. H96 timings covered fit only.

### H106 · descriptive external results · 2026-12-23 UTC

The choices were frozen in 594c0ea214f06f534dd1e0c1bea9f6df0864c744.
After all H99 queues finished, rechecked each decision and paired
H84 export. Independent aggregation reproduced every task ratio
and binary AUC difference. [Results](h106-summary.json) cover the
same 38 tasks and nine folds, including all 342 pairs.

| H106 relative to | Logloss ratio | W/T/L | Winning folds | Multiclass ratio | Binary Δ AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Refitted 0.1 | 0.981335 | 15/19/4 | 9/9 | 0.970015 | +0.000700 |
| Refitted trial 48 | 0.987651 | 15/14/9 | 6/9 | 0.972418 | +0.000228 |
| Stopped 0.1 | 0.945101 | 36/0/2 | 9/9 | 0.913394 | +0.003378 |

Relative to refitted 0.1, the largest gains came on jungle chess,
Covertype and riccardo. The worst task was cnae-9 at +0.26%.
Excluding the three H72 sensitivity tasks leaves ratio 0.990513.
The median task ratio was 1. Charging every required pilot and
selected refit increased rounds by 28.13% and nominal trees by
15.20% over refitted 0.1. All external comparisons are descriptive
on previously explored tasks. None determined later interventions.

## H110 and H111 · prospective 2026-12-23 UTC

H101 and H109 identified an interaction on TRAIN at the same
longer horizon, while H101 increased minority-class loss on one
task. Separate the two contributions on the identical 18 TRAIN
assessments. Retain the joint pilot horizons in every case. Only
two cells are missing per pair. H110 sets max_delta_step=1 alone.
H111 sets path_smooth=20 alone. Keep 0.1 and all other settings.

[Plan](h110-rare-components-plan.json) SHA256
cddbd0c9cc8155e0819f3689dfd7bc40934de191d3b2d2f0178193328c9ee96a.
Compare each against H109 plain at identical requested counts.
Require all pairs, both tasks improved, ratio ≤0.99 over folds
then tasks, and minority-class conditional logloss no more than
2% above the original H90 plain refit on either task. This last
guard checks whether either isolated setting avoids the H101
problem. Also report both against H101 and H90, minority AP,
AUC and the joint vs multiplicative single effects at matched
counts. Charge the H101 pilot for each intervention. All choices
use the earlier TRAIN evidence. No external comparison.

After H109 exit on Ruthenium, use a fresh copy, one worker, eight
threads, 100 rounds maximum, 324 s per fit, 3240 s computation,
3600 s AMLB and 3900+5 s parent guard. No new job after 08:55 UTC
or retries. Two local tests passed with one host-only skip.
Require real synthetic fits, transport and a separate audit.

H110 and H111 started at 08:02:35 UTC on Ruthenium, PID 224264
after bbe2909239638f4ff93fefa4ad6c0da6a74565c2. The new copy
passed three tests including binary fits and corruption rejection,
AMLB transport and separate synthetic audit. Verified 1,583
entries, 18 H109 controls, parent and child import paths and no
overlay. Manifest SHA256
2b1390846960cc6a8aec8c87ca894e1a7e2b2538123e116cf8778aa50c5742f3.

### H110 and H111 results · 2026-12-23 UTC

All 18 [Ruthenium jobs](h110-ruthenium.json) finished at 08:18:51
with 36 new fits. Workers exited. Verified 1,583 entries, both
reference stages, rows, model parameters and predictions. Each arm
retained all 959 rounds. Median AMLB time was 43.8 s, maximum 55.9 s.
Independent calculations reproduced all 30 task-level quantities.

[TRAIN results](h110-summary.json) for two tasks at the H101
horizons. Minority ratios compare to H90 at its original horizon.

| Arm | vs H109 | vs H101 | vs H90 | APSFailure minority | KDDCup09_appetency minority |
| --- | ---: | ---: | ---: | ---: | ---: |
| H110 bound | 0.901653 | 1.009550 | 0.941481 | 0.951036 | 1.115416 |
| H111 smooth | 0.966531 | 1.082192 | 1.009224 | 1.088675 | 1.079839 |

Both beat long plain on each task and both failed the minority
guard. Against H90, mean AUC changed by +0.001274 and −0.002697,
and mean minority AP by +0.012448 and +0.011669 respectively.
The ratio of the joint effect to the product of the isolated
effects was 1.024841 at the longer horizon. Each procedure would
pay 1,362 joint pilot rounds plus 959 refit rounds. Neither single
change resolved the problem on rare examples.

## H112 · prospective TRAIN calibration diagnostic 2026-12-23 UTC

H101 reduced majority loss on both tasks and raised rare-class
loss on KDDCup09_appetency. Neither isolated component prevented
that regression. Test whether a shift of the probability intercept
alone can correct it. Use only the 18 H101 and H90 TRAIN assessment
pairs. Determine the minority class on development rows.

Permute each ordered assessment partition with RandomState(104912)
independently of labels. Split alternating positions into halves.
On one half solve for a common shift of the minority log odds
such that mean probability equals that half's empirical prevalence.
Apply to the opposite half only, then swap. Clip inputs at 1e-15
and 1−1e-15. Reassemble all predictions in original order. Check
the intercept by bisection and Brent's method. Apply the same
procedure to the plain refit as a diagnostic control.

Require all 18 cases, both task losses improved and geometric mean
ratio ≤0.99 against unadjusted H90, no task with minority ratio
above 1.02 and no aggregate increase relative to unadjusted H101.
Report calibrated vs calibrated, class losses, AUC and minority
average precision. No tree training, new hyperparameters or
external data. Each prediction requires a separate labeled
calibration sample in addition to the trained model. This changes
the data budget. Two tests passed including held-out label changes,
odd sizes and extreme probabilities.

### H112 results · 2026-12-23 UTC

Pushed d165b79a4e6a50d9c36ee7a3c88e036d5c969c81 before the
[read-only extraction](h112-ruthenium.json). Verified both pinned
sources and matched every raw metric to H101. Checked both root
solvers, common half assignments and all 40 task-level contrasts
independently. No additional trees. All 36 joint shifts were
positive, with median log-odds corrections of 0.501 on APSFailure
and 0.453 on KDDCup09_appetency.

[TRAIN results](h112-summary.json) passed the gate. Corrected joint
vs H90 had loss ratio 0.916030, with task ratios 0.858504 and
0.977410. Minority-class ratios were 0.776117 and 0.980335, and
majority-class ratios 1.108200 and 0.967691. Against unadjusted
H101 the overall loss ratio was 0.982259. The majority-class ratio
was 1.546453 while the minority ratio was 0.863948. Mean AUC and
average precision changed by −0.000164 and −0.000894. Different
shifts across halves can affect pooled rankings. Comparing both
calibrated procedures gave ratio 0.920605. Plain calibration alone
had ratio 0.995030 vs H90. These estimates depend on extra labels
from the opposite half and on the class distribution.

## H113 and H114 · prospective TRAIN diagnostics 2026-12-23 UTC

H112 used labels from a separate calibration half. Every fitted
joint intercept was positive. Test whether the minority frequency
from the actual model development rows can replace those labels.

* H113 uses the H112 partition and raw H101 joint predictions.
  For each half solve the logit shift on the opposite unlabeled
  batch to match the development prevalence. Apply it only to the
  held-out half. Use the same gate as H112 and compare to labeled
  calibration. Require identical inputs, counts and assignments.
* H114 checks the sensitivity of H112 and H113 to a change in
  class composition after calibration. Hold predictions fixed.
  Reweight class-conditional losses with half, unchanged or double
  the empirical evaluation odds of the rare class. Compare each
  method against unadjusted H101 under identical weights. For each
  method require ratio ≤1.002 and no task above 1.02 in all three
  scenarios. This is a hypothetical label shift with unchanged
  conditional errors.

Require all 18 pairs and use fold geometric means then equal task
weights. No fitted tree, external prediction, score or threshold
search. The stratified split favors a stable prior. A separate
unlabeled batch is still required. Two local tests passed.

### H113 and H114 results · 2026-12-23 UTC

Pushed f590f2384a29ad7f34f407416a6e0c96e7a12364 before the
[extraction](h113-ruthenium.json). Matched both source manifests,
all 18 probability hashes, development counts and assignments.
Independently reproduced all 26 task-level calculations from the
class losses and raw counts. [Results](h113-summary.json) involve
two explored tasks only.

H113 passed. Compared with H90 the loss ratio was 0.909938,
0.847159 on APSFailure and 0.977370 on KDDCup09_appetency.
Minority ratios were 0.765164 and 0.979839. Majority ratios were
1.096477 and 0.969271. Mean AUC rose 0.001291 and mean minority
AP rose 0.012143. Overall loss ratios were 0.975728 vs H101 and
0.993350 vs H112. The batch correction uses additional predictions
under a stable development prior.

H114 failed for both fixed corrections. At half, unchanged and
double minority odds, ratios vs H101 were 1.057319, 0.975728 and
0.922749 for H113, and 1.063940, 0.982259 and 0.929236 for H112.
Both tasks regressed at half odds. These are weighted simulations,
with the original calibration held fixed.

## H115 · prospective TRAIN sensitivity check 2026-12-23 UTC

H114 showed that a fixed calibration can be harmful at lower
prevalence. Test one adaptive correction with an additional
unlabeled batch sampled under the new prevalence. This is a label
shift simulation using the same 18 H101 TRAIN prediction arrays.

Permute by RandomState(104915) and split into three parts. Rotate
their roles. Calibrate the intercept to development prevalence on
one original part. Simulate a shifted batch on a second part by
removing every other rare example at half odds or every other
common example at double odds. Keep all examples at unchanged
odds. Labels serve only to simulate availability and to score
held-out predictions. Maximize the binary mixture likelihood on
the batch probabilities using the development prior. Keep that
prior for a flat likelihood and bound probabilities at 1e-15 and
1−1e-15. Apply the estimated change in log odds on the third part.
Pool all held-out predictions before reweighting as in H114.

Compare to raw H101 and the same three-part correction with fixed
prior. Require 18 pairs, the H114 guard at all three odds and both
tasks improved against fixed calibration at half odds. Two local
tests passed. No training, external labels or parameter search.
This diagnostic requires representative source and target batches
and assumes stable conditional score distributions.

### H115 results · 2026-12-23 UTC

Pushed 870edaa3a4961d8f9a397065c78bc98edbfface9 before
[extraction](h115-ruthenium.json). Verified the 1,566 H101 files,
all 18 inputs, development counts, original class losses and
weighted ratios. Independent aggregation reproduced all 18
task-level comparisons.

[H115](h115-summary.json) failed. With half, unchanged and double
odds, loss ratios against raw H101 were 1.713795, 1.474994 and
0.973754. The corresponding ratios for fixed calibration using
the same thirds were 1.065813, 0.981150 and 0.926052. On
KDDCup09_appetency the estimated minority probability reached the
numerical lower boundary in 9/27, 6/27 and 1/27 batches respectively.
The task ratio reached 2.86245 at half odds and 2.18929 without
a shift. APSFailure had no such boundary estimates. Neither adaptive
nor fixed correction passed the shift guard. Close this diagnostic
without changing the shift grid or fitting a corrective threshold.

## Campaign conclusions · H73–H115 · 2026-12-23 UTC

Across 14 training stages, [accounting](h73-h111-accounting.json)
from the [job auditor](../../../examples/advanced/diagnostics/audit_rate_campaign.py)
gives 1,956 completed AMLB diagnostics and 5,184 distinct calls to
train models. H99/H100 reused 184 complete assignments. Totals exclude
synthetic tests, previous H72 development and postprocessing of stored
predictions. Summed reported AMLB duration was 186,338.4 seconds
across three hosts. This sum includes different kinds of diagnostics
and concurrent work on separate hosts. All training queues exited.
The local regression suite passed 71 tests with 27 host-only skips.
Stage-specific preflight results are recorded above.

* Trial 48 transferred a smaller average improvement to nine other
  folds. The result is sensitive to task mix. Training again on all
  available TRAIN rows after early stopping provided a larger and
  more consistent gain across tasks than changing the rate alone.
* A conditional second pilot merits a future independent evaluation
  when training budget permits. Start at 0.1. Use trial 48 with
  the ten-class cap. Only try a higher proposed rate if the plain
  pilot retained all 100 rounds, or a lower proposed rate if it
  retained fewer. Keep the lower stopping validation loss, prefer
  plain on ties and refit the single chosen model on all TRAIN rows
  at its retained horizon. H104 passed on separate TRAIN assessment
  rows. H106 describes the corresponding full TRAIN estimates.
* The [quality and cost comparison](h106-pilot-tradeoff.html) shows
  why shorter training, improved probabilities and improved ranking
  need separate checks. H98 reduced total fit time but used more
  nominal trees. H105 did not recover the one-percent gain on a
  smaller round budget. H107 and H108 failed to replace local
  evidence with a historical prior.
* The high-class cohort supports further investigation of bounded
  leaf updates with smoothing. For rare binary outcomes the horizon
  interacts strongly with the leaf settings. The calibration results
  depend on the class distribution and on additional batches.

The comparison uses a single LightGBM node in FEDOT on 38 explored
AMLB tasks. Dionis was excluded following its earlier timeout.
Fold 3 was the original development fold. The other nine TRAIN
sets overlap and the outer estimates are descriptive. No outer
result determined a follow-up modeling choice. No change was made
to deployed models, defaults, the optimizer or PR 1467.

## H116 · prospective live H106 integration · 2026-12-24 UTC

[Fixed plan](h116-integrated-h106-plan.json) for 390 paired comparisons
on 39 classification tasks and all ten official folds, including Dionis.
This is a single-model AMLB test of two FEDOT pipelines. Evolution,
tuning and ensembles are outside this model-capacity experiment.
The native arm fits one ordinary FEDOT LightGBM with stopping. The
candidate invokes the new opt-in `fit_adaptive_lightgbm` API. It returns
one fitted pipeline for inference. Existing models and defaults are unchanged.

Use H68 leaf limits and row sampling. Pay for a 0.1 pilot first.
Apply trial 48 with the ten-class cap. Only test a higher rate after
100 retained rounds or a lower rate after fewer. Compare stopping
logloss at the retained iterations, prefer 0.1 on ties and fit the
winner on all TRAIN rows with that iteration limit and no validation
set. Record actual rounds, including any truncation. No TEST input
enters that API. The common time callback for at least 100 classes
gets 25% of 324 seconds on **both** arms, leaving time for expensive
model conversion and TRAIN inference following the H63 timeout.
This changes the timing control for Dionis. Each pipeline still has
324 seconds, computation 3240, AMLB training and duration 3600 each.
Allow 3900 seconds externally plus five seconds for termination.

Use separate AMLB processes, one worker per host with eight threads,
260 jobs each. Pair within host, alternate order and set the same AMLB
and FEDOT seed 104916 + fold. Native LightGBM keeps its own internal
defaults. Stop new starts at 20:37 UTC on December 25 before the
22:07:48 UTC deadline. No retries. Verify sources before each job.
After all three queues stop, reconstruct decisions from curves and
boosters and check paired splits, labels, CSV exports, probabilities,
scores and timing. Require 390 valid pairs and a geometric mean
candidate/native logloss ratio at most 0.99, averaging log ratios
within task first. Separately report coverage, available pairs, binary
AUC, multiclass loss and time. Previously explored outer scores are
descriptive only. No follow-up selection may use them.

All hosts passed seven initial tests, the real AMLB transport smoke
for both arms and nine final tests including rejection of a corrupted
decision. The first Windows collection hit a PyArrow DLL import failure.
Loading decision functions independently gave four local passes with
five host checks skipped. Each new integrated-h106-20261225 stage
verified inherited H73 sources and froze 1544 files. Manifest hashes
in Ruthenium, Copper and Dysprosium order follow.

* `4703888e386e93673beafe9e7f59f12c4dcef66e081c163be8fd2d9fdff1bf35`
* `26b255884d24acffae788281b51c7315fcf6724a8c5ace81cf0ba98e77211ff7`
* `70420a0628737f55e94bc0251b844a149e17407880c19585de6379d32d7150af`

### H116 launch · 2026-12-24 UTC

Pushed b1241b573d6686af392c2ca5585630174d062fbe and verified
1544 entries again on each host. Dysprosium started at 22:21:24
(PID 225044), Ruthenium at 22:21:25 (242416) and Copper at 22:21:26
(3279266). Observed the isolated parent and framework child paths
and no defaults overlay. No external comparison before all queues
terminate.

## H117 · prospective adaptive rate and leaf safeguards · 2026-12-24 UTC

H93 and H94 improved TRAIN assessment on high-class tasks at 0.1.
H104 found further gains from selecting the learning rate locally.
An update bound changes how quickly a tree can correct residuals.
It can also change the pilot horizon and the decision to test
a slower rate. Test the interaction against H106 on the next
assessment part. No H116 score informs this comparison.

[Plan](h117-adaptive-leaf-joint-plan.json) for the five H93 tasks
with at least ten classes across the nine H90 folds. Take part 2
of the five-way TRAIN split, seed 104890. Its assessment rows are
disjoint from parts 0 and 1 within each task and fold. Development
samples overlap and tasks have been explored. Run the plain H106
procedure and then the same procedure with path_smooth=20 and
max_delta_step=1 on every pilot and the final fit. Both use model
seed 104732 and select independently at the retained iteration.
Only stopping validation curves enter the decisions. The fixed
plain export satisfies the AMLB interface. Exclude all outer
predictions, labels and scores from H117 analysis.

Require 45 valid TRAIN pairs, geometric mean loss ratio at most
0.99 over folds then tasks, more wins than losses and no task above
1.02. Report second pilots, choices and charged rounds for both
arms. Same 324/3240/3600 s limits with a 3900+5 s external guard,
eight threads and no retries. One worker only after the local H116
queue finishes. No new starts at or after 20:37 UTC on December 25.
Two local H117 tests and two aggregate checks passed. Require
host preflight and synthetic AMLB transport plus an independent
TRAIN audit before each new immutable queue.

## H118 and H119 · prospective interruption checks · 2026-12-24 UTC

H116 Dionis fold 0 failed on the candidate after a real fit. It
retained ten rounds but logged nine multi_logloss values. The native
control retained 22 with 21 logged. Both splits have identical hashes.
The original H116 checks require a complete curve. The clock callback
raises LightGBM's early stop exception with the current evaluation
before the history recorder appends it. This is execution evidence.
H116 fails complete coverage and remains unchanged. No failed score
is treated as an infinite loss.

* H118 accepts a missing final entry only for a one-round gap with a
  nonempty finite curve, best_iteration equal to the retained count
  and a finite nonnegative validation score for the correct metric
  at that iteration. Confirm the exception on binary and multiclass
  synthetic data, using prediction logloss to within 1e-10. No copying
  the preceding score. The separate H116 read-only audit counts the
  actual trees and the shorter log on native controls where no choice
  uses the value. It preserves failed candidate status. Before any
  H117 preflight, use this endpoint check for its pilots and apply
  the same 81 s native callback for at least 100 classes on both
  arms. Retain the original curve and a separate endpoint record.
* H119 tests continuation on every Dionis fold with exactly one
  saved H116 candidate pilot and the documented missing endpoint.
  Freeze eligible folds and their evidence hashes after queue exit.
  Reuse every initial booster. Only the previously missing 0.075
  pilot and chosen full refit may train. Require the exact input
  labels, both split hashes, a match to the prior logged round
  within 1e-8 and a match of the second pilot endpoint to saved
  validation predictions within 1e-8. Recompute the initial endpoint
  from its actual trees on that same validation set. Keep 0.1 on
  ties. Preserve all earlier costs by conservatively adding the
  previous whole process to the 3240, 3600 and 3900 s checks.
  Both new fits retain the 324 s cap and 81 s callback. The result
  is a separate staged estimate paired with the original native
  control. It cannot change H116 completion or establish the runtime
  of an uninterrupted corrected fit.

Require synthetic continuation, real transport, independent audit
and all source checks before the new jobs. The H116, H117 and H119
queues never overlap on the same host. The last-start deadline is
unchanged. No external scores enter this protocol. The local combined
test run passed 18 checks with nine host-only skips.

### H118 verification and H119 eligibility · 2026-12-25 UTC

Dysprosium finished H116 at 04:03:27 UTC with 250 valid job markers
and ten failed candidates. All ten failures met the predeclared
Dionis criterion. After checking worker exit and the 1544 source
hashes, froze [all ten input records](h119-continue-stopped-pilot-plan.json)
including original process, failure, label and booster hashes.
Ruthenium finished at 04:07:56 with 260 completions. Copper is still
active. No outer scores have been compared.

Following 0c3c9ac3, H118 passed on both released hosts with native
time stops at round two and only one logged observation. Confirmed
the second-round score from actual probabilities. Both preflight
suites passed 13 tests and the synthetic AMLB transport audit.
H119 continued from two retained trees to a four-round 0.075 refit
on the synthetic case. The H117 smoke exercised all six fits.

* H119 Dysprosium, 1547 files, `89f4dfd3f28779d3a711d789de7a8fff5c15b80d386979dc334ad71945e5ddfa`.
* H117 Ruthenium, 1568 files, `1be9dcdfd5392f886534f8658b419c148b5d4a86714128a6c92c949e3d890d51`.

### H117 and H119 launch · 2026-12-25 UTC

After push 0382b2b9 and a fresh manifest check, Ruthenium started
H117 at 04:10:17 UTC with PID 275594 and Dysprosium started H119
at 04:10:47 with PID 262563. Verified both isolated parent and child
paths, with no overlay. Copper continues H116.

## H120 · prospective second pilot cost check · 2026-12-25 UTC

H104 paid for 133 second pilots and selected only 80. The second
curve can be screened against the first at equal cumulative step
size. Use all 342 H90 TRAIN partitions, matching the H103 extracts.
When H104 calls for an extra pilot, compare its logloss at cumulative
learning rate 3 with plain at round 30. This means rounds 40, 20
and 15 for rates 0.075, 0.15 and 0.2. If both observations exist,
the challenger is no better at that point and it has never beaten
the retained plain loss, stop there and keep plain. Otherwise retain
the H104 decision. Charge every evaluated prefix and the actual
requested refit horizon. Keep assessment outcomes out of the rule.

Require at least 10% fewer second-pilot rounds, fewer total rounds,
TRAIN assessment geometric ratio at most 1.002 against H104 and
at most 0.99 against plain, with no task above 1.02 against H104.
Average log ratios over folds then tasks. Report changed choices
and nominal tree cost separately. This is a prefix replay on
explored TRAIN data. No new fits or wall-clock inference. Two
local tests passed before extraction.

## H121 · prospective native metric reconstruction · 2026-12-25 UTC

H119 reached the new pilot and rejected the unbounded natural
logarithm check on the earlier saved iteration, before any refit.
LightGBM 4.7.0 [MultiLoglossMetric](https://github.com/microsoft/LightGBM/blob/v4.7.0/src/metric/multiclass_metric.hpp)
floors the true-class probability at [kEpsilon](https://github.com/microsoft/LightGBM/blob/v4.7.0/include/LightGBM/meta.h),
the float literal 1e-15f. On fold 0 the first 355 tree intercepts
with leaf updates ranged from −6.26 to +29.55, making probabilities
below that floor plausible. This is a new hypothesis about validation
accounting. The two failed stages remain failed.

Reconstruct FEDOT preprocessing and the same split without fitting.
Verify both split fingerprints against both frozen pilots. On each
eligible interrupted fold, compute raw and native losses on the
previous and final 0.1 iterations and the final 0.075 iteration.
Save true-class probabilities. Require the previous logged value and
the observed alternative score to match within the original 1e-8
tolerance using LightGBM's actual floor. Check the raw discrepancy
separately. Never relax the tolerance. Only then perform the missing
all-row fit at the original selected rate and number of iterations.
Stop the remaining queue after any failure. Neither pilot may be
trained again. Charge both prior processes against all three budgets.
The final fit uses the same 81 s native limit and 324 s pipeline cap.
No inference on validation rows is used to select anything beyond
the original H106 choice. No outer result is used for adaptation.

The [H119 audit](h119-dysprosium.json) verified 1547 files after
queue exit at 04:41:21 UTC. All ten proposals were saved and all
ten previous-round assertions failed. None reached a final fit.
[H121 eligibility and hashes](h121-retained-score-refit-plan.json)
cover the ten cases. Two local tests passed with one skip. All three
passed on Dysprosium including an exact replay of the H119 synthetic
selection with both pipeline and LightGBM fitting forbidden. The new
1543-file stage manifest is `d051eb55c7c3f24c65a9a530a4aaf5e4c97d62371e7562a79426c896c083e7f8`.

### H116 and H121 · audited external scores · 2026-12-25 UTC

H116 finished on Copper at 05:29:28 UTC. All workers exited. Of
780 independent AMLB launches 770 produced valid results. Exactly
ten failed, all on the H106 side of Dionis, after the first real
fit. **The registered complete-coverage gate failed.** Checked all
1544 entries per stage, command identity, process limits, retained
trees and parameters, decisions, split and class hashes, probabilities,
CSV truth, argmax and AMLB scores. The H118 audit on Dysprosium
accounts for the missing log entry on time-stopped native controls
without imputing a selection score. Transfers used compressed shards
where a single output was truncated. Hashes matched after decoding.
[Host audits](h116-ruthenium.json) also cover [Copper](h116-copper.json)
and [Dysprosium](h116-dysprosium.json).

H121 started after a403bce0 at 04:45:32 UTC on Dysprosium, PID
267266. The [1543-file audit](h121-dysprosium.json) verified ten
completions at 05:28:36. Every previous endpoint had one to five
true-class probabilities below the floor. Raw logloss differed
by 0.0000200 to 0.0001373. The native convention reproduced all
ten logged scores within 4.3e-13. Both split hashes matched and
the competing scores passed independently. Four selected 0.075
and six kept 0.1. All ten full refits were time-limited to 6–9
rounds against the selected 9 or 11. Native retained 22–23.
Conservatively charged durations were 547.4–620.4 s per candidate.
No earlier fit was repeated. These ten are staged results.

| External comparison to one native FEDOT LightGBM | Pairs | Logloss ratio | Task W/T/L |
| --- | ---: | ---: | ---: |
| [H116 complete cases](h116-summary.json) | 380 | 0.904589 | 32/0/6 |
| H121 staged Dionis only | 10 | 1.343834 | 0/0/1 |
| [Combined description](h121-summary.json) | 390 | 0.913816 | 32/0/7 |

The median combined task ratio was 0.965990. Removing the two
largest relative gains, Covertype and riccardo, gives 0.952358.
The 22 binary tasks gained 0.004907 mean AUC, with 20 gains and
two losses. The 17 multiclass tasks including staged Dionis had
a logloss ratio of 0.883794. On Shuttle the 10.22% geometric
regression corresponds to small arithmetic mean losses of
0.000513 and 0.000617. These are familiar datasets with overlapping
TRAIN samples. The single-node experiment does not measure AutoML
search performance or isolate rate selection from refitting.

Across the 380 uninterrupted pairs H106 invoked 188 second pilots
and selected 126 alternatives. All 380 full refits retained the
requested count. The geometric AMLB duration ratio was 1.382717.
Summed durations were 31,408.3 versus 19,226.1 s, with 77,871
versus 32,951 rounds. Timing includes evidence collection.
Independent calculations reproduced the task and overall ratios.

### H117 launches and H120 TRAIN result · 2026-12-25 UTC

After H116 completion on all hosts, Copper and Dysprosium both
passed 13 tests and the synthetic transport and replay audit.
Verified 1568 files each and isolated parent and child paths.

* Copper started 05:35:23 UTC, PID 3416497,
  manifest `70f09a610617c280298516d80262ac74b4699ab2bc43f24b7b25d3497ff65a9c`.
* Dysprosium started 05:36:15 UTC, PID 273397,
  manifest `b7d15ad7f75f388562917dbbd3723e1559bcda4253f4e2c2489300e705dd6549`.

[H120 failed](h120-summary.json) after 5a36e00c. Verified the H90
manifests and 1551 entries on [Ruthenium](h120-ruthenium.json),
[Copper](h120-copper.json) and [Dysprosium](h120-dysprosium.json).
All 342 pilot summaries matched H103. Abandoning 63 candidates
missed 29 later choices. Extra rounds fell from 11,357 to 7,131
and total rounds from 65,139 to 60,925. The independent count
agreed. Relative TRAIN assessment loss was 1.010993 against H104,
worst task 1.175645, and 0.994611 against plain. The cost saving
does not justify this screening rule.

## H122 and H123 · prospective TRAIN tests · 2026-12-25 UTC

H116 and H121 execution evidence showed a large throughput difference
on the 355-class task. At 244 leaves the initial fits retained
10–11 rounds and every all-row refit shortened its requested horizon.
The 31-leaf controls retained 22–23. Test whether a per-class
support limit improves training under this fixed time allowance.
No external loss enters this decision.

[Plan](h122-throughput-leaf-limit-plan.json) on all ten Dionis folds.
Hold out part 0 of a five-way stratified TRAIN split with seed 104922.
Use only the remaining development rows for model selection. At this
size H106 prescribes 128 leaves and a single 0.1 pilot. Compare
with a limit of 28, the floor of development rows times 0.8 times
0.85 divided by class count and the native minimum of 20. This is
a heuristic, not a feasibility bound. Both arms use the same 81 s
callback, eight threads, 324 s pipeline deadline, 100-round ceiling,
seed 104732 and their own retained count for refitting. Alternate
arm order by fold. Export the control for AMLB but analyze TRAIN only.

* H122 requires all ten pairs, more than five fold wins and geometric
  mean assessment loss ratio at most 0.99 against H106 refit.
* H123 tests omitting the control refit only when a native time
  stop is observed. Reuse its actual pilot assessment probabilities.
  Require loss ratio at most 1.002 versus always refitting and at
  least 30% less measured pipeline fit time. No additional training.

Require host tests and synthetic transport and audit. Use one fresh
Ruthenium copy after H117 exit. Keep all earlier resource limits
and cutoff. Two local tests passed with one host-only skip.

Three host tests passed, including four real fits. The AMLB
synthetic transport and independent four-model audit passed.
Ruthenium froze 1543 files under manifest
`0769492aa3cd8e6c510c37b84df8d8d207b5fa42e64ccd7ed4525fc01ee79ce0`.

### H122 launch and H124 prospective check · 2026-12-25 UTC

H122 started at 05:42:36 UTC on Ruthenium, PID 281366, after
c7521d79 and another verification of 1543 files. Observed the
isolated parent and child paths without a defaults overlay.

Of the 29 later choices lost by H120, 28 used a faster rate. Its
comparison gave the plain model 30 rounds against only 15 or 20
for the faster challenger. At equal cumulative step size the plain
model had spent more work. H124 adds a second requirement. Abandon
only if the challenger also falls behind or ties the plain loss at
the smaller of 30 and the number of challenger rounds so far. The
plain reference then uses no more trees or cumulative step size.
The incumbent guard and all original checkpoints stay unchanged.

Use only pinned H120 TRAIN prefixes, the same H90 assessment,
charging and all H120 thresholds. This is exploratory since the
asymmetry was observed on these data. Two tests passed. No fits.

### H124 result and H125 prospective order test · 2026-12-25 UTC

[H124](h124-summary.json) after 60a82138 preserved 28 of the 29
choices H120 lost. It rejected 22 pilots, losing only Australian
fold 0. Ratios were 1.000016 to H104 and 0.983813 to plain. It
failed on cost. Second-pilot rounds fell from 11,357 to 10,449
(8.00% vs 10% required), total rounds to 64,209. No cutoff search.

On the same H90 development data, 27 of the 29 higher proposals
that retained 100 rounds beat 0.1 in stopping validation. H125
asks whether changing the order of whole pilots can avoid the cost
of a comparison. Start with the higher available rate. If the
pilot reaches 100 retained rounds, use it for the refit. Otherwise
try the lower rate if one exists, compare retained validation losses
and keep 0.1 on ties. Charge every evaluated pilot and one refit.
No prefix screens. Require 342 pairs, fewer total nominal rounds
and trees, geometric TRAIN assessment ratios at most 1.002 to H104
and 0.99 to plain, and no task above 1.02 to H104. The published
H120 TRAIN records and H90 assessment predictions suffice for every
action. Two tests passed, including absence of a second score when
skipping. No training, external adaptation or speed claim.

### H125 result and H126 prospective support routing · 2026-12-25 UTC

[H125 failed](h125-summary.json) after b1130eaf. The higher-first
order used 186 extra pilots versus 133, changing 13 choices. TRAIN
ratios were 1.000041 to H104 and 0.983838 to plain. The worst task
ratio to H104 was 1.003603. Nominal trees fell from 384,280 to
383,235, but rounds rose from 65,139 to 67,710.

H95 used expected class support to identify cases where training
longer was affordable. H105 skipped important comparisons by using
it to omit both pilots. H126 uses support only for **order**.
Start at the higher rate when 85% of the smallest development class
count is at least 1,000. Otherwise keep H104. Both branches retain
the option to run a second pilot. Use the same 342 TRAIN records,
unchanged H125 gate, no threshold search or additional training.
Two tests cover the original boundary and fallback comparison.

### H126 result and H127/H128 prospective TRAIN cost study · 2026-12-25 UTC

[H126 failed](h126-summary.json) after 6425a6ff. The order changed
in 108 cases. There were 159 extra pilots and 12 changed selections.
The TRAIN ratio was 0.999992 against H104, worst task 1.003603,
and 0.983789 against plain. Trees fell to 378,477 but rounds rose
to 66,306. Keep the original H106 order. Close this family of
ordering rules without tuning thresholds.

H116 execution logs identify six tasks with ten successful candidate
fits and median summed pipeline fit time at least 100 seconds.
[Panel and settings](h127-histogram-throughput-plan.json) are
determined from training time alone. Use part 3 of the same
five-way stratified TRAIN split as H117 on AMLB folds 0, 4 and 9.
Compare three full adaptive procedures. Each pays its own stopping
pilot, any conditional proposal and its selected refit. Rotate order
so each procedure is first once per task. Keep the H106 control
export fixed and exclude AMLB scores from the analysis.

* H127 uses 63 histogram bins rather than the native 255. This
  transfers the histogram cost mechanism described in the
  [LightGBM tuning guide](https://github.com/microsoft/LightGBM/blob/v4.7.0/docs/Parameters-Tuning.rst).
* H128 isolates the 0.9 per-tree feature fraction from the
  [AutoGluon GBM portfolio](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/tabular/src/autogluon/tabular/configs/hyperparameter_configs.py).
  Both interventions keep the H106 row sampling, leaves and
  validation policy. Never combine the interventions in this panel.

Require 18 valid comparisons per intervention, geometric mean
measured pipeline fit time ratio at most 0.90, geometric TRAIN
assessment loss ratio at most 1.002 and no task above 1.02 loss.
Use fold means in log space then equal task weights. Verify native
settings and input hashes. Two local tests passed and one requires
the host runtime. Require real synthetic fits, AMLB smoke and audit
before release on each idle host. Same eight threads and
324/3240/3600 s budgets, external guard and last-start cutoff.

### H122 and H123 · audited TRAIN results · 2026-12-25 UTC

Ruthenium finished at 07:22:51 UTC. Verified the pinned 1543 files,
ten jobs and 40 fits with aligned assessment rows and native trees.
[Evidence](h122-ruthenium.json) confirmed ten H122 wins. The
geometric assessment ratio was 0.710023 for 28 vs 128 leaves after
refitting. Control refits retained 7–8 rounds and support-limited
refits 17–19 under the same 81 s native allowance. H123 also passed.
All ten control pilots hit the native clock. Keeping them yielded
ratio 0.837992 against their refits and saved 45.72% of summed
pipeline time. Keeping the 28-leaf pilot would have given 0.881736
relative to its refit, an exploratory observation on TRAIN.

When the control ran first it retained 15–17 pilot rounds compared
with 8–9 in second position. For 28 leaves the ranges were 26–28
and 18–21. H122 still won in both orders with refit loss ratios
0.704593 and 0.715495. Order coincides with fold parity and could
reflect process state. This motivates separate-process measurements.

H127 and H128 were admitted after 1d130333 following three tests,
nine synthetic smoke fits and a separate audit on each released host.
Verified 1567 files and isolated parent and child paths on each.

* Copper started 05:59:22 UTC, PID 3425502,
  manifest `175787f35ede29f7d21338f89faeca0278a28add046cc2a2ed968de1fb0e7cac`.
* Ruthenium started 07:35:15 UTC, PID 286772,
  manifest `af23228bc4622d26f48e140803688c172a9e93c8323581d324cbc01dcdd6e34c`.

## H129 and H130 · prospective cold-process TRAIN comparison

[Fixed plan](h129-cold-capacity-plan.json) with four independent
AMLB processes per Dionis fold on Copper. Use the first of 16
stratified parts within the H122 development rows, seed 104929.
Assess on that 5% of TRAIN, disjoint from the H122 assessment in
the same fold. The remaining 95% restores the original leaf and
rate regime. Overlap with previous development rows remains.
Rotate arm order by fold. Model seed 104732. Do not select or
report external scores from these jobs.

* Measure the single native pipeline and the corrected integrated
  H106 API as two controls. The latter uses actual scores at native
  stops, including both pilots when required.
* H129 applies the H122 class-support cap (34 leaves), fits at 0.1
  with native validation and keeps that model. Require a clock stop
  on every pilot to interpret this as H123 plus the leaf cap.
* H130 uses the same leaves and step but spends one 81 s native
  allowance directly on all development rows with a 100-round
  maximum. No stopping split or second fit.

For each new procedure require 40 valid jobs in the panel, more
than five wins and geometric mean loss ratio at most 0.99 against
integrated H106, at most 1.002 against native, and at least 30%
lower geometric mean pipeline fit time against H106. Keep the
324 s pipeline and 3240/3600 s computation and AMLB limits. One
worker, eight threads, no retries and same campaign deadline.
Two local tests passed with one host-only skip.

All three Copper host tests, synthetic AMLB transport and independent
assessment audit passed. Verified 1543 files under manifest
`8a31c2bc32b8c168bc37a9715e03b17abe0a33cb22d8e359a402cc9d6088ff35`.

### H117 · audited TRAIN results · 2026-12-25 UTC

Dysprosium finished at 08:15:34 UTC. All three H117 queues exited.
Verified 1568 files per host and audited [Ruthenium](h117-ruthenium.json),
[Copper](h117-copper.json) and [Dysprosium](h117-dysprosium.json).
The [45 pairs](h117-summary.json) passed the gate on the five
tasks with at least ten classes, excluding the separate time-limited
Dionis study. Independent aggregation reproduced the geometric ratio
0.971534. The joint procedure improved 40 of 45 folds and all five
task means. Ratios were 0.955005 for mfeat-factors, 0.963870 for
Robert, 0.966456 for Helena, 0.973873 for Fashion-MNIST and 0.999035
for Volkert. There were 199 fits. Plain and joint used 10 and 9
extra pilots, both changed rates nine times. Total nominal rounds
rose from 8,340 to 9,087. Helena accounted for 286 additional refit
rounds. No external scores were compared.

After 9c818d7c Copper started H129 at 07:43:09 UTC, PID 3454026.
Dysprosium passed three H127 tests, nine synthetic fits and transport
audit. It started H127 at 08:18:14 UTC, PID 284150, after checking
1567 files under `af8c9064f48bcde5eafb29d5d3d537a8e1a9ebaf501b6f03fd5599725e3180e7`.
Verified isolated benchmark and framework paths on both hosts.

## H131 and H132 · prospective transfer to 3–9 classes

H117 improved all five high-class task means. In H80 and H81 the
individual interventions showed transfer risk at lower class counts,
including a large effect on Shuttle. Test whether the two changes
together transfer under H106 and whether a validation decision
protects tasks where they hurt.

[Panel](h131-leaf-transfer-plan.json) covers all eleven 3–9 class
tasks. Use AMLB folds 1, 5 and 8, TRAIN partition 2 of 5 with seed
104890 as in H117. Run both complete H117 procedures with their own
pilot decisions and all-development refits. Check equal split hashes,
actual leaf parameters, counts, classes and ordered probabilities.
The plain export is for transport only. No external comparisons.

* H131 always enables both safeguards on this cohort.
* H132 replays a decision using only each procedure's selected pilot
  validation loss. Choose joint only for strict improvement. Charge
  both sets of pilots and one selected refit in nominal rounds.
  The experiment itself pays both refits. No wall-time saving claimed.

For each require 33 valid pairs, geometric assessment ratio at most
0.99 against H106, more task wins than losses, worst task at most
1.02 and no geometric regression after removing any one task.
This sensitivity check guards against one exceptional gain dominating
the result. Two local tests passed, one host-only skip. Require
three host tests and audited synthetic AMLB transport on each free
host before release. Unchanged limits of 324/3240/3600 s and 3900+5
external guard. Sequential eight-thread jobs, no retries, unchanged
last-start cutoff.

### Using the experimental H106 integration

Pass labeled, single-target classification InputData as `train`.
For inference use compatible FEDOT InputData with the same features.

```python
from fedot.api.experimental.adaptive_lightgbm import fit_adaptive_lightgbm

run = fit_adaptive_lightgbm(train, n_jobs=8, seed=104916,
                            timeout=3240, fit_timeout=324)
probabilities = run.pipeline.predict(test, output_mode='full_probs').predict
print(run.selected.rate, run.selected.rounds, run.refit_rounds)
```

The function fits one node and returns the selected pilot metadata
and the actual refitted pipeline. A time stop can shorten the refit.
Use the seed option in sequential calls because it temporarily sets
process-wide random state. No H117 or later changes are enabled in
this API. [AMLB comparison](h106-amlb-logloss.html) separates the
uninterrupted and staged results.

### H131 launch and H133 prospective diagnostic · 2026-12-25 UTC

Ruthenium completed H127 at 08:32:32 UTC. Its [six records](h127-ruthenium.json)
passed independent verification. After 06e3be0c, three host tests
and a synthetic six-fit audit passed for H131. Checked 1568 files
under `040bdd72ce1d48586f727bee68d4c3b42ef25c349ef826f3d171ccea5dc065b7`.
H131 started at 08:39:09 UTC, PID 290371. The parent and child
paths were isolated. It finished at 08:51:42 and all [nine records](h131-ruthenium.json)
passed independent audit after worker exit.

H122 saved two time-stopped pilot curves on identical inputs. H133
asks whether the support limit improved logloss per iteration, or
whether more iterations at fixed time were needed. On all ten TRAIN
stopping splits compare the two curves at the smaller of the two
observed horizons. Reconstruct only the confirmed terminal scores
per H118. Factor the endpoint loss ratio into the ratio at matched
rounds and the further change through each observed endpoint.
Require a matched geometric ratio at most 0.99, at least six wins
and no regression in either order group. This uses the pilot's
own validation history, with no inference about the all-row refit.
Two local tests passed. No training or external data.

### H127, H128 and H133 results · 2026-12-25 UTC

Dysprosium finished H127 at 08:59:31 UTC. No workers remained.
The [last audit](h127-dysprosium.json) verified 1567 files. Across
the three hosts all 18 jobs passed execution checks, totaling 128
fits. Independent log arithmetic confirmed [both comparisons](h127-summary.json).
On TRAIN, 63 bins gave fit ratio 0.761089 and loss ratio 0.994543,
but Covertype reached 1.081457. Sampling 90% of features gave
0.926943 and 0.995344 with Covertype at 1.020771. Both procedures
failed their guards. Close unconditional use on the expensive panel.

H133 after beb99e88 passed two host tests, verified the H122 manifest
and 1543 files, and used only frozen TRAIN stopping histories.
[Matched pilot ratios](h133-ruthenium.json) reproduced independently.
At equal rounds 28 leaves lost to 128 on every fold, geometric ratio
1.030125. The additional rounds contributed a factor of 0.724152
for a final ratio of 0.745967. The matched ratios were 1.021566
and 1.038755 in the two order groups. H133 failed. The support
advantage in this pilot comparison depends on throughput.

Dysprosium passed H131 preflight and started at 09:03:40 UTC,
PID 287426 with 1568 verified files and manifest
`1938b721131e120c9cce0f7604bca2a996451db8c3d6884b2fede820b13a33f3`.
The parent and child paths matched. All 45 H117 pairs chose
the same rate across policies, including 0.075 throughout Helena.

## H134 and H135 · prospective width rule and interaction

H127 paid almost the same time at 63 bins on Albert and Covertype
with 71 and 54 features. The four tasks with 784 to 7200 features
saved 17–49%. Histogram work scales with the number of bins across
features. A table with at least 256 columns can have over 65,000
histogram bins under the default. Actual bin counts may be lower.
Use this fixed width criterion without screening further thresholds.

[Plan](h134-wide-histograms-plan.json) from the initial H116 TRAIN
booster headers. All eight qualifying tasks including four outside
H127. Four other AMLB folds 1, 2, 6, 8. Use part 4 of the five-way
TRAIN split with seed 104890, disjoint within each fold from H131
and the earlier parts. Require at least 256 actual model features.
Use the full H106 procedure per arm with its own validation decision
and refit. Rotate execution order equally, export only the plain
model for AMLB and ignore external outcomes.

* H134 compares 63 bins to plain H106 in all 32 cases.
* H135 asks whether compression preserves the joint leaf gains on
  both wide tasks with at least ten classes, Robert and Fashion-MNIST.
  Compare joint plus 63 bins with joint at 255 bins on eight pairs.
  Also require combined loss ratio at most 0.99 against plain H106
  without exceeding 1.02 on either task.

Each comparison of bin counts must meet the H127 thresholds of
0.90 fit time, 1.002 assessment loss and 1.02 worst task, with all
pairs valid. Use geometric fold means then equal task weights.
Same 324/3240/3600 s budgets, 3900+5 guard, one worker with eight
threads, no retries and unchanged cutoff. Two local tests passed,
one host-only skip. Require three host tests and an independent
synthetic AMLB audit following H131 exit on each host.

Ruthenium passed the three host tests, including a 260-column
ten-class four-arm case. The first transport smoke stopped on an
import before training because the AMLB child omits the stage root
from its module path. Added an identical copy of the H127 helper
alongside the new adapter in all three unstarted copies. Retained
the original smoke evidence. The second smoke and six-fit audit
passed with the same code.

### H129 and H130 · audited TRAIN results · 2026-12-25 UTC

Copper finished at 10:43:01 UTC. All processes exited. Verified
1543 files, all [40 cold-process jobs](h129-copper.json), booster
settings, pilot endpoints, row identities, assessment probabilities,
selection and budgets. Independent log arithmetic reproduced both
positive results. These are solely TRAIN assessment ratios.

| Procedure | vs integrated H106 | vs native | Fit time vs H106 | Wins vs native |
| --- | ---: | ---: | ---: | ---: |
| H129 keep 34-leaf pilot | 0.476640 | 0.961096 | 0.332814 | 9/10 |
| H130 direct 34-leaf fit | 0.491403 | 0.990863 | 0.316469 | 6/10 |

Both won all ten folds against integrated H106. The ten H129 pilots
all hit the native clock at 21–29 rounds. The uninterrupted corrected
H106 controls selected 0.1 throughout after 13–16 initial and 4–5
proposal rounds. Their full refits retained only 3–5 rounds. The
time allowance was unchanged. H106 assessment loss was 2.016397
times native on this panel. These measurements do not replace
any external comparison. Retain the validation pilot as the next
control because it had the stronger TRAIN result and keeps a stopping
check available if training finishes before the clock.

### H131 and H134 execution records · 2026-12-25 UTC

[Dysprosium H131](h131-dysprosium.json) finished at 09:09:39 UTC
with all nine jobs verified. Copper started H131 at 10:48:45 UTC,
PID 3504582 after three tests, six synthetic fits and verification
of 1568 files under `c3663ef974ee98fd603658be7635171bdf28542e4e0315c53b0c331f12f401c7`.

After 168fd4b2, the first two H134 queues passed host and transport
checks, verified isolated execution paths, completed and exited.
The third host remains reserved for its own H131 queue first.

* [Ruthenium](h134-ruthenium.json), 09:09:02–10:18:01 UTC, PID 295409,
  1571 files, `5d677d497e1b4363dc78810630bd323be5e8ffd4eabfbd36d65b650fe540d5cf`.
* [Dysprosium](h134-dysprosium.json), 09:11:36–10:34:25 UTC, PID 290850,
  1570 files, `2ad33a63f226c13a3b8d6e908b0dd5911475982590bbff7d3c74d60c3e12891d`.

## H136 and H137 · prospective sampling under a wall limit

H133 identified rounds as the source of the support-limited pilot
gain. H129 verified a single budget on the new assessment. Test if
cheaper tree construction can pay for additional useful rounds.
Keep the 34-leaf limit fixed independently of sampling fraction.
Use the H129 procedure and replace just its sampling method.

* H136 uses native LightGBM GOSS, with the default high-gradient
  fraction 0.2 and other fraction 0.1. Disable ordinary bagging.
  Check full root counts for nonconstant trees during the first
  ten rounds at rate 0.1, then measure the actual sampled fraction.
* H137 uses independent ordinary bagging at 0.3 every round. This
  checks whether a simpler random reduction suffices. The early
  rounds have different costs and data exposure across these arms.

[Fixed plan](h136-gradient-sampling-plan.json) on all ten Dionis
folds, evens on Ruthenium and odds on Dysprosium. Each comparison
stays on one host. Rotate the three fresh-process arms per fold.
Take part 1 instead of part 0 within the 16-way split of the H122
development rows for assessment. Verify no intersection with H122
or H129 assessment indices in that fold. Overlap between folds and
with earlier training inputs remains. No external scores.

For each alternative require all 30 jobs valid, time stops with
more than ten rounds in each pair and median nonconstant root
fraction within 0.20–0.45 for the alternative and 0.80–0.90 for
the H129 control. Exclude GOSS warmup from its fraction only.
Require geometric round ratio at least 1.10, geometric TRAIN
assessment loss ratio at most 0.99 and more than five fold wins.
No inference about absolute speed outside the native 81 s limit.
Same threads, pipeline and process limits, cutoff and no retries.
Two local tests passed with one host-only skip.

Both host suites passed three tests including native sampling
observed beyond warmup. The smaller synthetic AMLB transport case
and separate audit passed on each host with nine retained rounds,
so no post-warmup observations in that specific smoke. Verified
1542 files per stage.

* Ruthenium `08a2cd046ea0c3ea2dd5194294e83c47e6881b2339cfca3e217334c19f3f8837`.
* Dysprosium `21da07832f130bf1ffc2c24f37b15646196ed39e23472698e3080cb2fe007d1d`.

### H131 and H132 · audited TRAIN results · 2026-12-25 UTC

[Copper](h131-copper.json) finished all 15 jobs at 11:28:32 UTC.
The H131 checks covered 1568 files and all workers exited.
[Across 33 paired assessments](h131-summary.json) both rules failed.
The joint ratio was 1.010380, five task wins, six losses, worst
1.148926 on Shuttle. Choosing by validation used joint in 13 cases,
ratio 1.000490, five wins, three ties and three losses. It protected
Covertype but Shuttle reached 1.088609. Worst leave-one-out ratios
were 1.017055 and 1.006110. Nominal rounds were 7158 for H106, 7733
for joint and 12096 for selection. The evaluation paid for 167 real
fits. Independent scoring reproduced the results. Keep the 3–9
class policy unchanged.

Copper started H134 at 11:34:29 UTC, PID 3518624 after three tests
and synthetic transport plus audit. Verified 1570 entries against
`b57c062018871a7ab9016a19a41d312e5933c963a88d68419ed96ae9dcfe4159`. The isolated paths matched.
The overall H134 comparison remains pending. All **eight** H135
pairs are on the two completed hosts. Combined vs joint yielded
geometric ratios 0.998868 for loss and 0.600986 for fit. Combined
vs plain gave 0.972801 for loss and 0.760060 for fit. Neither
task breached a guard. Confirm again in the all-host aggregation.

### H136 and H137 · audited TRAIN results · 2026-12-25 UTC

After 07d751dd [Ruthenium](h136-ruthenium.json) ran from 10:53:12
to 11:58:02 UTC, PID 299445. [Dysprosium](h136-dysprosium.json)
ran from 10:53:10 to 11:54:41 UTC, PID 293901. Both verified the
isolated paths and 1542 entries each. Processes exited. All
[30 jobs](h136-summary.json) met the sampling and clock checks.
Separate host calculations reproduced the aggregate loss ratios.

| Sampling vs H129 | TRAIN loss | Wins | Rounds | Pipeline fit time | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| H136 GOSS | 1.032169 | 1/10 | 1.181039 | 1.096594 | Fail |
| H137 random 30% | 0.631416 | 10/10 | 1.591351 | 1.448427 | Pass |

At the same 81 s native allowance the smaller random sample bought
additional iterations. Its loss ratios by host were 0.624060 and
0.638859. **Total pipeline fit time increased.** This includes the
cost of handling a larger model after boosting. The gate targeted
native rounds and predictive loss under a 324 s pipeline cap.

## H138 · prospective high-class transfer at near-full size

H117 improved five task means at 80% development size. H135
indicates that joint regularization can coexist with histogram
compression on both wide high-class tasks. Changing development
size to 95% moves Helena across the 50,000-row boundary, changing
the leaf schedule and the rate proposal. Test the combined decision
at that scale, irrespective of how H134 turns out on other tasks.

[Plan](h138-near-full-leaves-plan.json) on the H117 cohort of five
tasks with 10–100 classes and its nine AMLB folds. For assessment
use the first of four stratified parts with seed 104938 within part
0 of the original five-way TRAIN split. Check disjointness with
H117, H127 and H134 assessment rows in the same fold. The subset
overlaps older development and H90 assessment data. Compare H106
with H117 plus 63 bins only for at least 256 columns. Alternate
order by fold position. Use native 81 s callbacks on both sides
at 100 classes. Recompute the schedule and pay each independent
selection and refit. Audit the actual model width category.
No external scores or test rows enter the choice.

Require 45 valid comparisons, geometric TRAIN assessment loss
ratio at most 0.99, more task wins than losses, worst task at most
1.02 and no leave-one-task-out ratio above one. Report full fit
times separately. Same 324/3240/3600 s budgets, 3900+5 guard, one
worker with eight threads, no retries or cutoff change. Two local
tests passed with one host-only skip.

Ruthenium and Dysprosium each passed three host tests and a
six-fit synthetic AMLB transport audit before admission.

### H134 and H135 · audited TRAIN results · 2026-12-25 UTC

[Copper](h134-copper.json) finished at 12:43:22 UTC. The worker
exited and 1570 entries verified. [All 32 jobs](h134-summary.json)
and 185 fits passed the independent checks. The H134 ratio was
0.807874 for pipeline time and 0.991352 for assessment loss.
Worst loss ratio 1.008339 on Robert. The 63-bin rule passed overall.
The four tasks outside H127 alone gave 0.908486 for time and
0.990696 for loss, a smaller saving. Two tasks took longer,
fabert and cnae-9. H135 passed at the previously reported ratios.
Independent aggregation reproduced all six overall ratios.
The width threshold has no direct evidence between 217 and 783
features in this panel.

Copper started H138 at 12:56 UTC after three tests, six synthetic
fits and audit, PID 3541794. Verified 1570 files under
`857372b637c64fdf000c5eb69f950f0047cfb2230d153b6700c86ef85ec49485`.

### H138 launches and H139–H140 prospective cost test · 2026-12-25 UTC

After e3bb9c6b both H138 stages verified 1570 entries, with the
expected isolated paths on each parent and child.

* Ruthenium started at 12:01:12 UTC, PID 303940,
  manifest `b1dd26ebff780eaf26f5769b2d4c5d7c9a8fca9f02962956d0581f4202fd7181`.
* Dysprosium started at 12:01:09 UTC, PID 298642,
  manifest `d0e1bf44f34a1f2c5968dda71acf462b935f6f3784be46ebb6245f6f82f30521`.

H137 increased full pipeline time even though the boosting clock
was fixed. FEDOT Operation.fit calls predict_for_fit on the whole
training input after fitting. The final node has no downstream
consumer here. The single-node experiment also discards the return
value of Pipeline.fit. Test the cost of just this output. Avoid any
change to inference, validation predictions or intermediate nodes.

[Fixed plan](h139-root-output-plan.json) with four fresh processes
per Dionis fold on Ruthenium. Assessment uses part 2 of the H129
16-way split, disjoint within each fold from H122, H129 and H136
assessment rows. Rotate the four procedures. Apply the omission
only inside the new diagnostic call to a fresh standalone LightGBM
node without prediction cache or fold id. Restore the instance
method on exit. Record whether the operation requested a TRAIN
prediction and all native predict_proba row counts during fit.
The experimental caller explicitly accepts no returned TRAIN
output on the omission arms. This is not a general Pipeline.fit
replacement or a change to the API.

* H139 compares normal and omitted output at the same fixed 20
  rounds under the H137 sampling method. Twenty is below all the
  previous H137 native stop horizons. Require all ten pairs to
  reach 20 without time stops, identical uncompressed booster and
  TRAIN assessment probability hashes, equal assessment loss and
  geometric pipeline fit time ratio at most 0.85.
* H140 compares H137 plus the omission against H129 with its
  normal output. Both get the usual 81 s native allowance up to
  100 rounds. Require H139 success, native time stops throughout,
  more than five wins, geometric assessment loss ratio at most
  0.99 and geometric full pipeline fit time ratio at most one.

Both require all 40 valid jobs with identical paired inputs and
verified actual sampling, 324/3240/3600 s budgets, 3900+5 guard,
eight threads and no retries. No external comparisons. Two local
tests passed with one host-only skip. Require three host tests
and independent smoke audit upon H138 release.

### H139 preflight · 2026-12-25 UTC

[Ruthenium H138](h138-ruthenium.json) finished at 13:06:56 UTC.
All nine records and 1570 entries verified after worker exit.
The three H139 tests passed, including identical fixed-horizon
model text, synthetic assessment and prediction arrays. The small
transport case also ran successfully but its independent auditor
encountered an empty list of split roots. In this specific smoke
68 native training rows with 30% sampling yielded three one-leaf
trees. The [constant-tree audit](../../../examples/advanced/diagnostics/audit_constant_smoke.py)
verified the retained fixture directly, including all three tree
identities, absence of splits, native settings, loss, predictions,
one TRAIN output request and zero TRAIN probability calls.
No retraining or change to the main auditor. Verified 1546 files
under `14fdc095aa23202557f2733e4b7ee1506f267a316c33120c27a6cf021805a30a`.

### H139 launch and H141–H142 prospective large-table transfer

After ced8a3f8, H139 started at 13:11:35 UTC on Ruthenium, PID
308080. The isolated paths and 1546 entries verified.

H137 bought more iterations for a 355-class task with an early
clock stop. Test whether a 30% random sample saves end-to-end
pipeline fit time at larger row counts when H106 is free to use
its full iteration schedule. Small samples per leaf could reduce
quality. Test an additional correction for tree complexity.

[Plan](h141-row-budget-plan.json) on all four H116 tasks with
more than 100,000 TRAIN rows and fewer than 100 classes. This
is the H68 boundary for 128 or more leaves. Use AMLB folds
0, 1, 2, 5, 6, 8 and part 1 of the H138 subdivision. Hold out
about 5% of TRAIN for assessment. All three arms get their own
full H106 pilot decisions and refits. Keep the original rate
proposal from the development size and unscaled leaf budget.

* H141 reduces the per-round sample from 85% to 30%.
* H142 also looks up H68 leaves at floor(n × 30 / 85), scaling
  the nominal row count by the relative sample size. This uses
  the frozen schedule and no new leaf values.

Rotate order twice per task. Check actual native fractions in
model headers and median root row counts within 0.03 of target
on every large fit. Each alternative requires all 24 jobs,
geometric pipeline fit time ratio at most 0.90, geometric
assessment loss ratio at most 1.002, worst task at most 1.02.
Keep external outcomes excluded. Eight threads, sequential after
each host's prior queue exits, 324/3240/3600 s budgets, 3900+5
external guard, no retries and unchanged cutoff. Two local tests
passed, one host-only skip. Require three host tests and independent
synthetic AMLB audit per host before release. Only the transport
fixture with at most 90 rows may have no nonconstant trees.

[Copper H138](h138-copper.json) completed at 13:14:26 UTC. After
worker exit, 1570 entries verified and all nine jobs passed audit.
The H141 host suite passed three tests including different leaf
counts on real trees. The synthetic transport and nine-fit
assessment audit also passed.

### H138 · audited TRAIN results · 2026-12-25 UTC

[Dysprosium](h138-dysprosium.json) finished at 14:10:40 UTC. Verified
1570 entries, 27 jobs and process exit. The [pooled comparison](h138-summary.json)
passed with all 45 pairs and 180 distinct fits. Neither arm requested
a second pilot at this size. No refit shortened its selected horizon.
The joint procedure reduced geometric assessment logloss to 0.957660
of H106, winning 39 folds and all five task means. Worst leave-one-out
ratio 0.974894. Independent log arithmetic reproduced both the loss
and pipeline fit time ratios.

| Task | Loss ratio | Pipeline fit time ratio |
| --- | ---: | ---: |
| Fashion-MNIST | 0.965520 | 0.901012 |
| Helena | 0.949889 | 1.739414 |
| Robert | 0.987304 | 0.663644 |
| Volkert | 0.997571 | 1.221038 |
| mfeat-factors | 0.891718 | 1.210972 |
| Equal-weight geometric mean | 0.957660 | 1.089899 |

After 1a037f15, three tests and nine synthetic smoke fits plus
audit passed on each released host. Verified isolated parent and
child paths and 1570 entries for H141.

* Copper started at 13:17:19 UTC, PID 3549633,
  manifest `2fc3eeca848ed1a8016e733ca24ae442cf62a7f797e3acea40a2310ae5c3574a`.
* Dysprosium started at 14:13:43 UTC, PID 306195,
  manifest `71d0e7737eab3edb4e48099f6a5329879c9403725034a5224d770b3a4e849cbf`.

## H143 · prospective interaction with sampled rows

H138 improved all five task means at the cost of 8.99% more fit
time overall. On Helena the mean refit horizon grew from 28.1 to
49.9 rounds. H137 changed the number of rounds available under a
clock. Here the H138 refits reached their target counts. Test
whether using H137’s 30% sampling rate with joint safeguards helps
when throughput cannot automatically buy extra rounds.

[Fixed plan](h143-sampled-regularization-plan.json) on the same
five tasks, folds 0, 1, 2, 5, 6, 8. Reserve part 2 of the H138
subdivision, disjoint from H138 and H141 assessment parts. Rotate
H106, H138 and H138 with 30% sampling across positions twice.
Keep the original H138 leaf limits, rate rule, width criterion
and validation procedure. Verify native settings, counts, splits,
leaf updates, order and assessment probabilities. No external
comparisons.

Require 30 valid jobs. Against H138 require geometric fit ratio
at most 0.90 and loss ratio at most 1.002. Against H106 require
loss ratio at most 0.99. Require no task above 1.02 loss against
either control. Same sequential eight-thread limits of 324, 3240
and 3600 s and 3900+5 external guard. No retries or extension.
Two local tests passed with one skip. Require three host tests
and independent smoke audit after local H141 exit.

### H139 and H140 · audited TRAIN results · 2026-12-25 UTC

Ruthenium exited at 15:14:30 UTC. Verified 1546 entries, all
[40 jobs](h139-ruthenium.json), TRAIN prediction call counts and
independent arithmetic. At 20 rounds the omitted output gave fit
ratio 0.576987. The output itself accounted for 42.51% of summed
normal fit time. **H139 failed** because none of the ten fixed pairs
had matching combined hashes. Geometric loss ratio was 0.999200.
H140 therefore failed its prerequisite despite ten wins, assessment
ratio 0.637854 and fit ratio 0.685365 against H129.

The two serialized parameter sets matched in every fixed pair,
including all listed native seeds. Deterministic mode and forced
row and column layouts were off. The first 355 trees always matched.
Initial differences occurred at zero-based tree 355–357 in round
two and involved leaf values and usually leaf weights. This
suggests floating point reductions during training. These stored
boosters were serialized after the output decision, so this check
alone cannot locate the point of divergence.

[H141 Dysprosium](h141-dysprosium.json) finished at 14:27:12 and
[Copper](h141-copper.json) at 14:39:22 UTC. Both verified 1570 entries
after exit. Ruthenium H141 started at 15:20:50, PID 316717, after
three tests and transport audit with nine fits. Checked 1570
entries against `8f9417b274fb446e4c2e4faefd1c3f6de1ac4c0cb93e897b607a67556d9252fd`.

After b3abe2db both released hosts passed three H143 tests, a
nine-fit transport smoke and audit. All observed paths isolated.

* Dysprosium H143 started at 14:31:24 UTC, PID 308924, 1572 files,
  `7407dd23e2f3629fcf6951f17301863dd8a40daabe5324d3716f7335103f15a6`.
* [Copper H143](h143-copper.json) ran from 14:43:30 to 14:58:25 UTC,
  PID 3574034, 1572 files, `e9ec8ea7aea34e883f5e47f5580d72c3f53e0af44dbe07596b56218c7abdf311`.
  All six records passed audit.

## H144–H146 · prospective training and output isolation

[Plan](h144-deterministic-output-plan.json) on Copper. Use part 3
of the 16-way split within H122 development, disjoint from all four
previous assessment subsets in each fold. Six separate processes
per fold. Rotate and reverse order by fold parity. Capture the
uncompressed booster digest immediately upon return from native
fit before any FEDOT TRAIN prediction, then check it against the
serialized output booster. Charge the observer within pipeline time.
Use the same isolated single-node output interception as H139.

* H144 tests if variation exists before output. Two 20-round arms
  use automatic native settings with normal and omitted TRAIN
  output. Require at least one pair with different pre-output
  digests and no within-model digest changes in all 60 jobs.
* H145 pairs the same two procedures under explicit deterministic
  mode and forced column-wise histograms. Require equal model
  digests before and after the output step in every pair, exact
  TRAIN assessment probability hashes and losses, and geometric
  pipeline time ratio at most 0.85. Both fixed pairs must reach
  20 rounds under the same 81 s native cap without clock stops.
* H146 requires H145. With these deterministic settings test the
  30% sampled pilot without TRAIN output against 85% with output
  at 81 s and up to 100 rounds. Require all time stops, more than
  five wins, assessment ratio at most 0.99 and fit ratio at most
  one. Deterministic settings cannot guarantee equal clock horizons.

All gates require complete jobs and stable model digests within
each fit. No inference about historical uniqueness or the separate
contributions of the two runtime settings. No external comparisons.
Same 324/3240/3600 s budgets, external guard, eight threads, no
retries and no change to the last-start cutoff. Two local tests
passed, one host-only skip.

Copper passed all three tests including six procedures and a
synthetic AMLB transport audit. The pre-output digest matched the
saved model. Verified 1547 files against
`20363852421fa1705f544a7703a8c99d5437fdb2c286824feda2eb4be6c7462b`.

### H143 and H144 progress, H147 preflight failure · 2026-12-25 UTC

[Dysprosium H143](h143-dysprosium.json) finished at 16:23:19 UTC.
All 18 jobs passed audit. After ecd5666f Copper started H144 at
15:25:56 UTC with PID 3586559. Verified the isolated runtime paths.

H147 proposed using a leaf update to reclaim stopping rows without
rebuilding splits after H138. The [unadmitted plan](h147-refresh-leaves-plan.json)
covered 15 TRAIN cases with decay 0.9. Two local structural tests
passed. The Dysprosium synthetic preflight failed with a native
segmentation fault at lightgbm/basic.py line 5105 inside Booster.refit.
The trace establishes the call site only. No cause attributed to
any specific model parameter. No manifest, STARTED marker or jobs
directory was created. **Closed before admission**, zero AMLB jobs
and no performance or quality estimate.

Retained the original preflight in refresh-leaves-20261225.
The repository archive disables the native call, its test and
queue launch. Both safe local tests still pass. Original SHA-256
values for traceability follow.

* preflight/test1.log `96fb2a2b677cf8b9a3c8727635632fd49cc559db27f62e040cebec2d4aea0494`
* refresh_leaves.py `d3d4c2629aa7a7745388f30c795e6879a28a031022409082317854cfc33db2e9`
* test_refresh_leaves.py `c0be6f26476de14484f4384d01a3331d411c6df5a0947a0e59a4a2acdbbe57db`
* run_refresh_leaves.py `4820185ebc4eaf2dcb00a4d59a6d0bcd60579ac2f95f41776afdb2aa5dea5e0b`

### H141 and H142 · audited TRAIN results · 2026-12-25 UTC

[Ruthenium H141](h141-ruthenium.json) finished at 16:40:06 UTC.
All 1570 entries verified and all six jobs passed the separate
audit after exit. [Combined results](h141-summary.json) cover 24
cases and 190 pipeline fits. Independent products reproduced
the geometric ratios.

| Procedure vs H106 | Fit time ratio | Loss ratio | Wins | Largest task loss ratio |
| --- | ---: | ---: | ---: | ---: |
| H141, 30% rows | 0.908648 | 1.023091 | 1/24 | 1.039266 MiniBooNE |
| H142, 30% rows with scaled leaf limit | 0.837351 | 1.100602 | 0/24 | 1.358912 Covertype |

Both failed. The scaled leaf limit met the time target but made
the loss regression substantially worse on Covertype. There is
no support here for extending the Dionis rule to large tables
based on row count alone.

After b3abe2db Ruthenium passed three H143 tests and an audited
nine-fit transport smoke. H143 started at 16:42:21 UTC with PID
320512. Verified the isolated paths and 1572 files against
`0b095b5ea1663a1f1e5fef7f6ce83721a20975d84082713e0b1a5d72975c34cf`.

### H148 · prospective split sensitivity diagnostic · 2026-12-25 UTC

The first 5% assessment gave a particularly large gain on
mfeat-factors. The second sample on Dysprosium raised a concern
about the stability of this contribution. Compare the joint and
plain arms only across the two H138 and H143 assessment samples
using common folds 0, 1, 2, 5, 6 and 8. Require all five tasks on
both samples. Both protocols split part 0 with seed 104938 and
use separate parts 0 and 2. Within each fold the assessment rows
are disjoint. Development sets overlap, and each fit may include
the other arm's assessment rows from the other split.

Use the existing independently audited TRAIN losses only, with
no new fit or access to outer data. Require geometric joint/plain
ratio at most 0.99 on each sample, more than 15 of 30 paired
wins, task ratios at most 1.02 and every leave-one-task-out ratio
at most one. Require at least three tasks to improve on both
samples. Exploratory sensitivity check on partly known evidence.
Two synthetic tests passed including mismatched counts, missing
folds, task harm and single-task dominance.

### H149 · prospective cross-fitted temperature scaling · 2026-12-25 UTC

H117 limits individual leaf updates. This can change predicted
confidence even if the top class stays the same. Test whether a
single fitted scale can reduce residual multiclass logloss without
any new trees. Use [the frozen plan](h149-cross-temperature-plan.json)
and H117 TRAIN assessment probabilities only. Check both the source
manifest and earlier independent audit, recreate the original
partition and reproduce each recorded loss before transforming
probabilities. No outer files, booster fitting or extra inference.

On each of the 45 stored cases randomly divide the held-out 20%
of TRAIN into halves with seed 104949. Minimize logloss over a
single inverse temperature in [0.5, 2] using 36 derivative bisections
on one half. Apply it only on the other half, then swap roles.
Pool predictions in original row order and require unchanged
argmax. Independently validate the objective with a scalar solver
and recompute probabilities by normalized powers. H117 joint vs
itself is primary. Calibrating the plain arm is a diagnostic control.

Require geometric ratio at most 0.99, at least 23 paired wins,
no task above 1.02 and all leave-one-task-out ratios at most one.
These are explored TRAIN rows. A pass would still require a usable
source of calibration labels within the actual fit budget. Charge
up to 300 seconds per host for each read-only analysis and audit,
one process with eight threads after the host is released. Two
local and two Dysprosium synthetic tests passed including held-out
label perturbation and corrupted predictions. Dysprosium manifest
`82f8993830a09a3abbd5fab5b17197b924e2542c134b9ab943994988dbba7e46`.

### H149 partial evidence and H150 prospective transfer · 2026-12-25 UTC

After cf6d3160 [Dysprosium H149](h149-dysprosium.json) finished
27 cases in 19.73 s. A separate 9.00 s audit reproduced all
results. Joint scaling gave TRAIN ratios 0.999263 on Helena and
0.996991 on Robert, both with nine wins out of nine. On
mfeat-factors the ratio was 0.943800 and six of nine pairs improved.
The median inverse temperature was below one on the first two
tasks and above one on the third. The full H149 gate is pending.

[H150](h150-stopping-temperature-plan.json) asks whether a separate
calibration subset can be avoided. Transfer a single coefficient
fitted on the H138 joint pilot's existing stopping split to that
case's stored joint refit. Use every H138 case, including any
time-truncated refits. Keep the same inverse temperature bounds
and solver as H149. This changes both the source of the coefficient
and the development size relative to H149. Compare to the exact
same untransformed refit. Do not select among temperatures using
assessment labels. The stopping set already determined the horizon
and can be optimistic.

Read only feature columns from cached OpenML Parquet, use task
TRAIN indices in original order and stored TRAIN targets. Verify
the two original split fingerprints and full development fingerprint.
Reject mismatches or pilot stopping logloss error above 1e-8.
Verify the original refit loss within 1e-11, same top classes and
all adjusted probabilities by normalized powers. Independently
check the scalar optimum. No extra trees or access to outer labels.
Require all 45 pairs, geometric ratio at most 0.99, at least 23
wins, maximum task ratio 1.02 and all leave-one-task-out ratios
at most one. Reconstructing the coefficient is limited to 324 s
per case, 3240 s including prior H138 computation, 3000 s per host
phase and the same cutoff. One sequential process, eight threads.

One local test passed with two host skips. Three tests passed on
Dysprosium including an earlier synthetic H138 pilot with no new
fits. Frozen 1575 entries including the inherited files and tests,
manifest `1c3e2d3a34051c395b5a9b3dd37fb026337b7a05d9f2f46d1b75af1ad21dcfe1`.

### H150 partial evidence and H151–H152 design · 2026-12-25 UTC

[Dysprosium H150](h150-dysprosium.json) started at 16:51:51 UTC
after 93cc81d9. It completed all 27 cases in 263.09 s plus 11.33 s
for the independent audit. Helena improved in all nine pairs
with ratio 0.997164. Robert improved in five with ratio 0.999032.
On mfeat-factors the coefficient exceeded one in all nine cases.
Only one pair improved and the ratio of 1.077807 already fails the
task guard. Complete the other prespecified tasks regardless.

[H151 and H152](h151-pilot-temperature-plan.json) use the same
frozen stopping coefficients. H151 tests whether the benefit of
temperature scaling is larger for the pilot that supplied the
coefficient than for its refit. Use both sets of saved H138
assessment predictions. Require scaled/raw pilot ratio below one
and the geometric ratio of pilot effect to refit effect below one,
favoring the pilot on at least 23 cases and at least three tasks.
Also decompose each logloss difference by correct and incorrect
top class. A difference can reflect changed learning data as well
as stopping-set reuse. No unique causal attribution.

H152 tests keeping the calibrated pilot in place of rebuilding
the model on all development rows. Require loss ratio at most
1.002 against the unscaled refit and at most 1.02 per task.
Require geometric pipeline fit cost ratio at most 0.8. This
component cost excludes computing the coefficient and inference.
A pass would require a subsequent end-to-end timing test.

Require 45 valid TRAIN pairs and original H138 and H150 evidence
hashes. No additional fitting or threshold selection from these
rows. Use a second process with a separate softmax implementation.
Each process limited to 300 seconds on a released host. Two tests
passed locally and on Dysprosium. Dysprosium manifest
`1365213148334c7ef7a84c037db1079035269d0d08d7d61d6f007da793f93fb6`.

### H151 partial results and H153 prospective time test · 2026-12-25 UTC

After 3046a37d [Dysprosium H151](h151-dysprosium.json) completed the calculation
and independent audit on 27 cases in 8.05 and 4.17 s. Manifest
`1365213148334c7ef7a84c037db1079035269d0d08d7d61d6f007da793f93fb6`.
On mfeat-factors even the original pilot lost quality after scaling
with ratio 1.051397. Mean per-row contributions were +0.027008
from wrong predictions and -0.012880 from correct ones. Calibration
increased the penalty for being wrong by more than it helped on
correct rows. Retaining that scaled pilot gave 1.040857 compared
to the original refit, failing the H152 guard. The loss of quality
already appears before rebuilding the model.

[H153](h153-multiclass-patience-plan.json) tests a separate cost
mechanism on Helena. At 100 classes each extra round builds 100
trees. The nine H138 joint pilots used 30 rounds beyond the
selected point in every case. Median two-fit time was 69.51 s
against 39.90 s for plain. Limit the post-improvement wait to
1000 trees on this task, equivalent to ten rounds. Unlike the
earlier H70 curve replay, run the actual pilot and its own full
development refit with a fixed tail budget. Compare against 30
rounds. Use the same deterministic column-wise histograms on both
sides to test exact model preservation. All other H138 joint
settings retained, including 100 maximum rounds, 81 s native cap
and the ordinary terminal predictions.

Six sequential AMLB jobs on Dysprosium for folds 0, 1, 2, 5, 6
and 8. Use part 3 of the four-way split within H138's first 20%
pool. Alternate order. Each arm uses a pilot and a refit on the
same development rows. Require all 24 fits, matching validation prefixes
and selected horizons, complete refits, identical serialized tree
sections and exact held-out probabilities for both fits in every
pair. Require at least 60 total pilot rounds saved and at least
5% geometric improvement in total pipeline fit time. TRAIN only,
no extension to other tasks. Existing 324/3240/3600 s budgets
and 3900 s external guard, eight threads, no retries. Two local
tests passed with one frozen-runtime skip.

The initial synthetic preflight failed on strict curve equality
despite identical trees, probabilities and horizon. The largest
validation gap was 8.88e-16. Retained the original test log
`2da3d9986cf927651a461d9afe288e8a7287c0dd9426fdbfdacd523ffb7a2f50`.
Before admission set absolute tolerance 1e-12 on scalar curve
values only. A fresh copy passed three tests including a different
synthetic dataset. Its first transport smoke stopped on a missing
near_full_leaves import before training. Preserved the failed
smoke, added the missing helper copy to the child import path
and confirmed all four smoke fits with matching trees and arrays.
Verified 1573 entries in multiclass-patience-v2-20261225,
`3c861ef77f41052095b8a566fc63a1f7720d1843114d3a7f1e2885d778d92eae`.

### H153 · audited TRAIN results · 2026-12-25 UTC

After 652ad1da [Dysprosium H153](h153-dysprosium.json) ran from
17:04:53 to 17:21:40 UTC with PID 321276. Verified the isolated
parent and child paths, worker exit, all 1573 entries and all
24 fits. All six pairs retained the same 48–51 rounds. Every pilot
and refit had matching serialized tree sections and identical
assessment probabilities. Maximum absolute difference along
the common validation prefixes was 1.33e-15. **Passed** with 120
fewer evaluated pilot rounds, equivalent to 12,000 trees, and
a geometric fit time ratio of 0.922748. Both procedures used
deterministic column-wise training. Results apply to Helena only.

### H154 · prospective two-fit output test · 2026-12-25 UTC

[Plan](h154-terminal-pair-plan.json) contingent on both H153
and H145. In H153 a shorter stopping tail removed 20 iterations
per pilot and saved 7.73% of the two-fit time. Test whether the
remaining non-training cost can be reduced in both fits. On
Helena use H153's ten-round patience, deterministic column-wise
histograms and 81 s native cap on both sides. Compare normal
outputs with suppressing only the unconsumed TRAIN prediction of
each fresh single-node pipeline. Both calls must have no cache
and no downstream consumer. Preserve all explicit evaluation
predictions. The diagnostic observer hashes each booster on
return from native training within the measured fit time.

Use part 1 of the four-way split within H138's first 20% pool
on AMLB folds 0, 1, 2, 4, 7 and 9. Alternate order. Require all
six pairs, 24 valid fits with normal stopping and complete
refits, one TRAIN prediction per normal fit and zero per
omitted fit. Both pilots and refits must have exact matches for
each pre-output and post-output model digest across arms, plus
identical TRAIN assessment probability digests. Require geometric
total pipeline fit ratio at most 0.90. No changes to the API,
defaults or outside model code. One sequential worker and eight
threads, same 324/3240/3600 s budgets, 3900 s external guard,
no retries and no extension of the last-start cutoff.

Corrected a local parser error before host tests. The first
Dysprosium synthetic preflight failed after one fit because
the diagnostic wrapped the estimator before the per-pilot
endpoint recorder was installed. Retained the failed log
`d8fcc1e9dabb7b057b2c814cbfa350fa641c495ad8def0be2a12989f4b0354fe`.
In the new copy the observer forwards the active recorder.
Two local tests passed with one skip. Three host tests and an
audited four-fit transport smoke passed. Verified 1578 entries
in terminal-pair-v2-20261225,
`2efb79173c915c42e5cf9e87f23dea4ab82b6bb9a2e63ac9a88acd2db0725a1b`.
No main H154 job before the independent H145 audit.

## Final internal checks for H143 through H154, 25 December

H143 finished at 17:43:29 UTC. All 1572 Ruthenium entries
verified. The [30 observations](h143-summary.json) include
180 fits on TRAIN. Sampling 30% of rows reduced the geometric
fit ratio to 0.782885 against the regularized 85% arm, but its
assessment logloss ratio was 1.073019 with losses on every task.
H143 failed. [H148](h148-summary.json) passed its separate check
of regularization at 85% versus plain on disjoint 5% assessment
subsets over the same six folds. Ratios were 0.956266 and
0.981222 with 25 and 23 wins out of 30 respectively, 20 in
common. Four tasks improved on both subsets. The worst ratios
after leaving one task out were 0.973863 and 0.989011.
mfeat-factors went from 0.889003 to 1.014680.

[H149](h149-summary.json) passed on 45 internal assessments.
Cross-fitted temperature calibration on separate labels gave
0.984642 for the joint arm (42 wins) and 0.985563 for plain
(41 wins). Transferring a coefficient from stopping data to the
refit in [H150](h150-summary.json) failed at 1.012777 despite
31 wins, including a task ratio of 1.077807 on mfeat-factors.
[H151 and H152](h151-summary.json) both failed. Calibration
helped the pilot relatively more than the refit (0.992088,
36 wins) but the pilot ratio itself was 1.004764. Keeping the
calibrated pilot instead of refitting cost 0.499398 of the fit
time and gave 1.018499 loss with only six wins. All values
come from TRAIN. No further outer evaluation or deployment.

[H144 on Copper](h144-copper.json) ended at 17:59 UTC with
1547 entries verified. The independent audit found 57 valid
runs and three fold 9 failures from disk quota exhaustion in
AMLB (fast, support and omit). Even the fast run with diagnostic
output is a failed job. No retries. H144, H145 and H146 all
failed completeness. Before and after hashes were stable within
each valid fit. With automatic histogram choice no pair had
identical pre-output hashes in ten comparisons. With fixed
deterministic settings all nine available pairs matched exactly
on booster and probability hashes, with a fit ratio of 0.630319.
The nine clocked pairs gave fit and assessment loss ratios of
0.710419 and 0.640163. These partial results are descriptive.
H154 was cancelled before launch because H145 did not pass,
despite the separate H153 result.

## H155 prospective full evolutionary benchmark

The expanded authorization is for full search in both arms
beyond 24 hours. Freeze the [protocol](h155-evolution-h106-protocol.md),
[plan](h155-evolution-h106-plan.json) and [host manifests](h155-manifests.json)
before launching 780 fresh jobs on 39 classification tasks.
Each host receives 130 pairs with alternating order and identical
seeds per fold. Compare ordinary FEDOT and H106 in eligible
LightGBM nodes, with native composition and tuning, one sequential
worker per server, 1h8c, no retries. All pilots and refits share
the node budget. Require all 390 valid pairs and an equally
task-weighted geometric logloss ratio at most 0.99. Only compare
outer scores after all queues finish. Report actual use in search
and retention in the final graph separately.

Each v2 host verified 1524 entries including synthetic evidence.
The isolated adapter SHA-256 is
`c21cbca49f0e296c11e13bd977d90365aa6c92d91ab0f4a3c21ac61f25086302`.
The original adapter is retained. The initial local suite gave
71 passes and 31 skips, followed by two worker test passes.
All 13 host tests passed per server. The first synthetic version
mistook a FEDOT time limit for a tuning override. The correction
and the Copper temporary storage change both precede the freeze.
No benchmark jobs were started during preflight.

## H155 live launch, 25 December 2026

[Startup evidence](h155-startup.json) after prospective push
`2b288db88abc9ac8f840cbce1317885783ed3aa2`. Dysprosium started
at 18:17:28 UTC, Ruthenium and Copper at 18:17:33. All three
shards verified 1524 hashes again. Observed one queue, benchmark
parent and actual FEDOT child per host, expected isolated
imports and no defaults overlay. All entered real composition
on fold zero with seed 105155. Australian and car were baseline
first. The blood-transfusion candidate recorded six completed
H106 fits at the observation time. No terminal jobs or outer
comparison at that snapshot.

The separate local collector checks status hourly for up to
13 days without changing training or restarting jobs. It reads
the three independent reports only after all 780 jobs settle
and verifies the transferred bytes and manifest identities.
Two synthetic tests exercised the terminal summary and rejected
early access. A live status-only probe confirmed all three
worker PIDs. Collection depends on local uptime and connectivity.
Remote queues and their per-host audits run independently.

## H155 progress on 29 December 2026

[Direct status](h155-status-20261229.json) at 09:33 UTC.
All three original queue processes, AMLB parents and FEDOT
children were active. The manifest digests matched the pins.
Of 372 terminal jobs, 360 passed the initial runner checks
and 12 failed. Both sides passed in 178 pairs. All 180
successful candidate runs completed an H106 fit and 49 kept
one in the final graph. These counts precede terminal audits.

Copper recorded child exit 137 in both arms of guillermo
on folds 0 through 4. Each coincided with one kernel OOM kill
of Python with 22.56 to 22.75 GiB anonymous RSS, 8.7 to 41.8 s
before the parent exited. This is a timing match. The logs
lack child PIDs for independent attribution. On segment,
baseline fold 2 encountered an unseen category in XGBoost.
Candidate fold 3 exceeded both limits at 3675.1 s training and
3715.1 s total. Seven distinct pairs are already incomplete,
so the strict 390-pair gate cannot pass. Continue every planned
job without retries and compare available pairs only after
all queues settle. No outer scores were compared.

The local status collector had exited after its first sample.
A fresh, hash-checked copy recorded all three live queues
at 09:33 UTC. Remote execution and terminal audits do not
depend on the local collector.
