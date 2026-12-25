# H155. Transfer H106 into full FEDOT evolution

## Question and decision

Does the H106 rule at eligible LightGBM classification nodes
improve final out-of-fold logloss when FEDOT can freely select,
combine, tune and refit its models within one hour? H116 tested
a fixed learner. Here the final graph may exclude LightGBM.
This is a new paired benchmark, authorized past the original
24 hours. Results from the prior learner comparison are not
observations in this test.

Freeze the [39 tasks and ten folds](h155-evolution-h106-plan.json)
before launch. Use a fresh baseline and candidate for each pair.
Keep both sides on the same host. For pair index 39 times fold
plus zero-based task index, assign the remainder modulo three
to Ruthenium, Copper and Dysprosium respectively. Even indices
start with baseline, odd with candidate. The model and tuner
seeds both equal 105155 plus fold. There are 130 pairs per host,
260 jobs per queue and 780 unique runs. No retries or adaptive
changes based on outer results.

## Intervention

Run the actual AMLB best_quality adapter, Fedot.fit, GPComposer,
native tuning, final fit and prediction. No graph injection,
restricted topology, population or generation cap. Both arms
disable portfolio, paid all-row tuning, quantile adjustment
and remaining-time final fit. Both have the same operation and
composition observers. The baseline uses the original fit path.
The isolated candidate intercepts eligible default lgbm fits
using only the current node's training input. Skip multi-output,
unavailable validation and incompatible hyperparameters.
The controlled parameter set and comparisons to default values
are explicit in evolution_h106.py.

Use H106's leaf rule, 85% row sampling and a 0.1 pilot with up
to 100 rounds. Run the proposed-rate pilot only under the
existing rule. Choose by internal loss, then refit at the
chosen horizon on the node's full training input. Retain the
native estimator. Each invocation draws from the same deadline
for that node, divided by remaining steps, including the refit.
Respect the existing pipeline allowance, at most 324 seconds,
and cap each native call at 81 seconds with 100 or more classes.
Charge all work to the real clock. The models, defaults,
shared server installations and past copies stay unchanged.

## Execution and storage

One sequential worker per host with eight threads. AMLB 1h8c,
3240 seconds API allocation, both training and total AMLB time
at most 3600 seconds. External guard 3900 seconds with up to
five seconds to terminate. Preserve incomplete and failed jobs.
Verify each shard before launching and before each job.
Run h155_worker.py with host and pinned manifest SHA-256,
which invokes run_h155.main directly and replaces the finished
worker with audit_h155.py. Earlier run_evolution_h106.py and
audit_evolution_h106.py are preflight references only. The
summary shares the same job list. A recognized infrastructure
error stops that queue without a retry.

Use separate caches. On Copper use a private directory on
/dev/shm for the job cache and temporary transport, with a
6 GiB free-space check before each job. This avoids dependence
on NFS for the largest temporary files but can increase memory
pressure. Persistent user quota remains a risk. The other
hosts use their own job directories for caches. Use warning
logging and place redundant generation snapshots in the
disposable cache on both arms. After process exit and idle
checks, inventory and remove only that job cache. Preserve
results, predictions, final history when produced, logs and
operation evidence. The [Copper inventory](h155-copper-derived-cache.json)
records 14 previously removed derived cache files. The input
sources were retained.

## Audit

After each queue finishes, verify the manifest and exact plan,
commands, seeds, exit statuses, cache inventories, score hashes,
history, composition events, probabilities, classes, label
digests and durations. Recompute logloss and binary AUC. Check
H106 decisions from node sizes, classes, pilot records and
native timing limits. Count attempted and retained interventions
separately. An incomplete history or missing evidence requires
review. Never convert a failure to an infinite loss.

Compare only after all three queues are terminal. Require the
same rows, ordered labels, classes, seed and metric within each
pair. Use the geometric mean of candidate divided by baseline
logloss across paired folds and then equally across tasks.
The gate requires 390 valid pairs and a ratio at most 0.99.
Report partial estimates separately, failures by arm, binary
AUC differences, multiclass loss, durations and coverage.
Do not select further variants on these outer results. Passing
does not enable the intervention by default.

## Preflight

The first synthetic integration detected that the automatic
per-node fit limit was incorrectly treated as an explicit model
override. Version two shares that limit across the pilots and
refit. No benchmark jobs ran on version one. Tests include
binary and multiclass agreement with the single learner,
serialization, tuning overrides, command coverage, two storage
paths, refusal to restart and automatic handoff to the auditor.
All three hosts passed seven integration, four storage and two
worker tests. Local tests passed with platform-specific skips.

Synthetic parent-to-child checks used one generation, population
four and four tuning iterations only in preflight. Ruthenium's
baseline made zero H106 fits. Dysprosium's candidate made 12
and retained one in the final graph. Copper's storage check
made eight and selected CatBoost. All three returned valid
30 by 3 probabilities and completed real composition. These
checks do not compare quality or speed.
