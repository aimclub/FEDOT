# H43: full classification benchmark of the quantile-logit integration

User authorization2026-12-01: test the modification on the entire benchmark
and continue searching for improvements concurrently. Default scope follows
the existing official setup: small+medium+large,39classification tasks, all10
OpenML folds,1h8c. An optional scope question was sent; absent a different
selection, this complete suite is used. It is not the newer71-task paper suite
or the separate regression experiments.

## Fixed comparison and scope

780 NEW jobs: baseline/candidate for each390task-fold pair. Both use a new
immutable copy of the validated H29 source/vendor/harness; paid-allrow policy
disabled, portfolio disabled, original native CatBoost behavior preserved.
H25/H26 opt-in tuner seed is enabled equally on both sides:104729+fold, also
the model seed. Native best_quality search/evolution/tuning/final refit remain.
No supplied graphs, task-specific knobs or quality-directed ordering. Both
use sequential FEDOT/n_jobs8. Baseline has _quantile_logit=false; candidate true.

Only an exactly two-node primary scaling->logit graph with multinomial labels,
lbfgs solver and usable FEDOT feature-type metadata can activate quantiles.
Binary tasks, other solvers, multioutput, missing role metadata and other graph
topologies retain the original strategy. Numeric FLOAT roles with>2values and
absolute training skew>.99 receive normal quantiles; encoded roles are excluded.
All representation fitting uses only the current training partition. Transform
and prediction use retained state. This adapts H42's raw pandas-role screen to
actual FEDOT roles AFTER pipeline preprocessing, and is not bitwise H42 transfer.

Public estimator hyperparameters, including max_iter, are preserved. No new
1000-iteration default is imposed: if FEDOT supplies sklearn's native100, it
stays100. Eligible fit uses one sklearn LBFGS pass, scoped joblib threading and
8native threads. SciPy callback stops after an accepted iterate; no restart,
extra fit, loss feedback, explicit C sweep or solver change.

Each eligible operation gets min(7.1911199996s, remaining90%pipeline deadline),
with1s tail reserve (20% if enclosing allowance<5s). Preprocessing and optimizer
overhead are charged. Pipeline/Fedot/AMLB guards remain authoritative. Callback
is NOT hard realtime preemption inside a long preprocessing/optimizer step.
Exhausted preparation produces a recorded failed graph evaluation, not a free
fallback refit or larger budget. Deadline travels in an exclusive process-local
scope visible to func_timeout's worker thread; it never enters graph parameters,
descriptive IDs, cache keys, model history or serialized hyperparameters.

This is a NEW user-authorized full-suite hypothesis. It does not restart H21,
rerun its failed cache/policy mechanism, reopen H11/H12/H38/H40/H41, or modify
any STARTED source/results. The full suite includes ordinary fold7 under this
different fixed mechanism; no posthoc substitute folds are added.

## Queue and resource controls

Pair index=(39*fold+taskindex); assign index modulo3 to Ruthenium/Copper/Dysprosium.
260jobs/host, pairs remain on the same host; reverse arm order on alternating
pair indices. One trainingworker/host,8threads; no subagents. Existing caches
and datasets are read through ordinary AMLB, with new exclusive run/cache and
evidence directories for every job. No dependency installs/default mutations.

Each job: max_runtime3600s, API3240s, native pipeline/refit allowance324s as
configured by the unchanged adapter. Require AMLB duration AND training_duration
<=3600 for validity. External wait3900+max5killgrace is operational overhead,
not extra training budget. Maximum nominal compute780h; three hosts need about
11days of full training budgets, up to~12days with wrapper allowances.

Validate the frozen manifest before each job. STARTED paths cannot be reused;
no retries or automatic cap extensions. Failed model/task jobs remain explicit
and do not select the next task. Three consecutive recognizable infrastructure
failures stop the shard. Any lingering training processes stop advancement.
Progress is append-only. No scheduler is recreated; persistent bounded queues
are the benchmark execution itself.

## Prospective evaluation

Freeze code/plan/protocol and push BEFORE any main job. Do not alter the candidate
based on these outer results. Record missing/invalid/over-budget jobs separately;
exit0 alone is insufficient. After terminal results: manifest first, read-only
audit of score files and saved probabilities/classes/rows, source/seed/graph/
resource evidence, then paired task-weighted analysis. Failure-rate nonregression
and descriptive task-balanced logloss/rank changes are separate from activation
counts and time. No infinite synthetic loss for missing jobs. No automatic
default promotion based on aggregate results. Earlier TRAIN adaptation means
the suite is not an untouched independent generalization claim.

Required final report: every task/fold/arm status; activation/fallback/failure
counts from operations.jsonl; matched valid pairs and missingness; classification
logloss/AUC as appropriate; paired timings; aggregate with equal task weighting;
individual regressions. Any quality thresholds selected later are exploratory.
Do not silently remove hard datasets or choose only successful pairs without
reporting the excluded population.

## Preflight evidence

New synthetic seed104775/104776 only; no main OpenML task evaluated before
admission. Unit checks cover real Pipeline.fit, learned float-role masks,
clone/pickle/exact saved predictions, unchanged binary path, unchanged graph
cache identity during fitting, exhausted-time rejection and actual adapter
factory/Fedot.fit/fullTRAINrefit. Queue tests cover all780 unique jobs, disjoint
shards, matching seeds, reversed arms and rejection of empty/failed scores.

Local initial FEDOT imports failed due existing pyarrow.dataset Windows DLL;
no installation attempted. Pure tests pass, host-only tests marked accordingly.
Host initial4pipeline tests passed32.31s; actual factory/API1passed22.78s.
First transport attempt failed exit127 before training because the NEW harness
had no venv link. Added a link to the EXISTING framework venv, preserved failed
artifacts, and used new preflight paths. Both synthetic actual parent/caller/
callee/adapter/live-evolution/tuning/refit/predict runs then passed:
training104.310133/105.744351s<=120, finite30x3probs/exact labels. Both selected
scaling->lgbm, so this validates transport/lifecycle, not final quantile selection.
The final deadline-scope refinement is separately covered by the final real
pipeline/cache-identity/API tests; earlier source/log versions are retained.

Remote proof includes stage-local preflight logs and all source snapshots.
Common source/vendor/model hashes are inherited from H29, whose1505manifest
entries were checked before copying. The only copied adapter edit installs the
experimental module when its explicit flag is true. Shared/deployed/defaults,
local model code, PR1467, old archives and user-untracked files stay unchanged.
VPN remains disabled. Further ideas are researched/tested separately and will
not be inserted into the running frozen comparison.

Final host checks:7PASS17.83s, including unchanged cache identity during actual
pipeline fit and the revised clock scope through actual adapter/API.
