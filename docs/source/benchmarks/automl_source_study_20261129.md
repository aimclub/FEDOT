# AutoML source transfer and public AMLB analysis, 2026-11-29

Continuation requested by the user. All experiments remain isolated diagnostics;
H21/fullfold7, H11/H12 and completed screens remain closed. No default promotion.

## Public AMLB: provenance and method

Source: [AMLB 2023Q2 raw results](https://github.com/PGijsbers/amlb-results/blob/43a87ff4c44f847f5c785ca1c8714c8e9ddfb7f0/data/amlb_2023Q2.csv),
repository commit `43a87ff4c44f847f5c785ca1c8714c8e9ddfb7f0`.
The official local AMLB website links this repository. Its README labels these
raw results as work in progress. Do not mix them with combined 2021/2023 data.
CSV SHA is recorded in `amlb-public-comparison-20261129.json`.

AutoGluon 0.8.0 benchmark = best_quality; hq = high_quality plus
optimize_for_deployment. LightAutoML = 0.3.7.3. All compared rows use aws.docker,
with 1h8c_gp3 and 4h8c_gp3 analysed separately. These historical versions differ
from the pinned modern source checkouts studied in this campaign.

Exclude ALL rows for duplicate framework/budget/task/fold keys (68 rows).
Unlike the repository cleaning notebook's sort-by-result/keep-last rule, this
does not choose the best retry. Pair only common task/fold finite results.
Report missing results separately, not as infinite losses. Average each metric
over paired folds within each task, then weight tasks equally. AUC differences
and loss ratios are not pooled across problem types. Ties use absolute 1e-8.
Durations use the same paired rows with finite positive timings; prediction
duration is the recorded batch wall time, not per-row latency or deployment cost.

The pandas implementation is independently audited using stdlib csv/Counter/
statistics. Audit also checks coverage and complete-ten-fold sensitivity.
Artifacts: `amlb-public-comparison-20261129.json` and
`amlb-public-comparison-audit-20261129.json`. One test verifies exclusion of
duplicates/missing results and equal task weighting. The first test fixture
reused task IDs across types; corrected to unique IDs. An initial JSON export
rejected NaN in duplicate records; its partial file is retained, and final export
uses JSON null for missing scores and serializes before opening the destination.

### Multiclass results (AutoGluon relative to LightAutoML)

| Budget / preset | Paired folds / tasks | Wins / losses | Median task logloss ratio | Training ratio | Prediction ratio |
|---|---:|---:|---:|---:|---:|
| 1h / benchmark | 269 / 28 | 24 / 4 | 0.8891 | 1.069 | 3.407 |
| 1h / hq | 270 / 28 | 22 / 6 | 0.9362 | 1.024 | 0.389 |
| 4h / benchmark | 260 / 27 | 25 / 2 | 0.8829 | 0.908 | 1.893 |
| 4h / hq | 270 / 28 | 22 / 6 | 0.9491 | 0.898 | 0.188 |

Ratios below one favour AutoGluon for loss/time. These are medians of per-task
ratios, not ratios of global medians, and different rows have different cohorts.
Complete-ten-fold sensitivity: benchmark 1h wins22/25, median0.8888; 4h wins23/25,
median0.8829. HQ wins20/26 at each budget, medians0.9362/0.9491.

Coverage matters: LightAutoML has270/300 finite multiclass results at each budget;
AutoGluon benchmark299/299 unambiguous at1h (two duplicate rows excluded) and
290/300 at4h; hq291/300 and299/300. Successful-pair comparisons can be optimistic
about reliability. No claim of statistical significance or causal attribution.

Binary benchmark wins28/41 and29/41 tasks, median AUC differences+0.0009082 and
+0.0010272; hq26/41 and25/41, +0.0004163/+0.0007147.
Regression benchmark wins24/33 and22/33, RMSE ratios0.9835/0.9851;
hq19/33 and17/33, ratios0.9968/0.9990. Only three regression tasks have allten
paired folds for benchmark1h after conservative duplicate exclusion; see audit.
The larger multiclass gap and quality/inference tradeoff motivate studying
representation and refit policies, but do not prove which mechanism caused it.
There is no matched current FEDOT row here, hence no new FEDOT ranking claim.

## Source-derived H36: remove empirical duplicate features using TRAIN only

AutoGluon pinned `64bd5b4b6631da65cadd77860a5b0dbee899f7f3`,
[DropDuplicatesFeatureGenerator](https://github.com/autogluon/autogluon/blob/64bd5b4b6631da65cadd77860a5b0dbee899f7f3/features/src/autogluon/features/generators/drop_duplicates.py#L238)
uses first-occurrence codes to identify categorical columns with equivalent
partitions, even when category names differ. File SHA
`5d4ec97dd3d57cd04b45e26a1ecd302d9bbd86a993160d6a81b2434335c297dc`.
Its sampling options are not copied. Its numeric conversions are not assumed
safe for large integers. New independent implementation verifies every row,
preserves numeric dtype and requires identical missing masks, keeps the first
column, and freezes selected names for prediction. No target argument exists.
Category equivalence on TRAIN is empirical, not guaranteed on future data;
feature removal can change feature sampling/regularization and thus predictions.

LightAutoML pinned `2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a`,
[reader/base.py](https://github.com/sb-ai-lab/LightAutoML/blob/2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a/lightautoml/reader/base.py#L545)
filters mostly-missing/constant columns; SHA
`150074a42e17f20208d55e01ffb02a20ac0a34e5952e37a4605dedf29820a353`.
This is a separate idea, not a claim it implements the same duplicate mechanism.
FEDOT obligatory preprocessing filters incorrect/missing-heavy features and
converts types; the inspected path has no duplicate-column elimination.

### Prospective protocol (before main TRAIN scan)

Stage `train-redundancy-20261129`, Ruthenium only. New minimal pandas/numpy
diagnostic copy; no inherited runtime/vendor/adapter changes or training imports.
Copy only trusted retained H16 `train-frame.pkl`:7413rows/800columns/85categoricals,
SHA `ad782296d101ef98b07affe6c4ddba1b5f370254341456df29bd06b72863e9b0`.
All1471 source-manifest entries verified before copy; original manifest SHA
`1d37a1f4d29158c558b04332fa3fd4c90d8ad49f59c821213d183450e355006e`,
auditSHA `984a772039964e4f2d09ec45694bd253e54d10c237a0d7139cdfa036e48fbe21`.
No target/test/OpenML read, no old prepare rerun. No main scan before commit/push.

One full-frame fit/transform of the new filter, zero model fits. Gates: exact
shape/roles/inputhash; independent exhaustive Python-scalar/categorical-bijection
mapping agrees with hashed candidate grouping; retained values/index/dtypes
unchanged. Applicability requires at least one removable column. If none, close
this mechanism on this TRAIN without training, threshold changes or dataset search.
Positive applicability does not admit automatic model/fullpair/default changes:
a separate fold-local predictive/resource protocol would be needed.
Scan<=60s/stage<=120s/external150s+5killgrace, one process,8threads,no retries.
After terminal FIRST verify manifest, THEN separate read-only framework Python
audit; compare saved JSON except stage_seconds and verify actual process absence.

Local filter3testsPASS; host preflightv1 failed import due an installed regular
examples package shadowing the minimal namespace. Added only three empty package
markers to the new stage; hostv2 all3PASS1.27s. Both logs retained. Algorithm and
test sources unchanged. Tests cover >2**53 integer distinctions, signed zero,
missing masks, category bijections/unseen labels, last-row discrepancies beyond
sample sizes, schema mismatch and fixed predict mapping. No main data scanned yet.

