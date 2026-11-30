# H42: remove process dispatch latency for a single multiclass optimizer

Prospective2026-11-30. H41 audit identified the missing clock component:
quantile preprocessing2.01-2.04s; optimizer entered at4.45-5.25s; every candidate
stopped after ONE accepted iteration. Entry-minus-prep2.41-3.24s covers dispatch,
serialization, worker imports and preoptimizer setup, NOT solely processspawn.
H41qualityPASS1.8774156vs2.7497417, but times4.839314/4.770858/5.547212s versus
allowances4.906900/4.461870/4.358974: twofail, combined1.380178x>1.25. H41closed.

DISTINCT mechanism: scoped joblib threading backend executes the single
multinomial LBFGS task in the current process. Keep n_jobs8 and native BLAS/
OpenMP8, no concurrent trainingmodels. No worker startup/arrayserialization
needed for that task. This is informed by H41 execution evidence, not changing
quantiles/solver/tolerance/thresholds/ceilings or retrying a frozen stage.
Keep H41 single-pass accepted-iteration callback and1s tail reserve unchanged.
Installed/default/source/model files never modified; scoped diagnostic contexts
restore backend/threadlimits/function hooks. No new objective/predictioncalls.

New threaded-quantile-20261130/Ruthenium, verify37H41hashes beforecopy. Same
retainedfabert7413x800TRAIN/sevenclasses/threefoldsplit42, fit-onlyskew>.99normal
quantiles1000/seed104769, C1/lbfgs/maxiter1000/tol1e-4/model104735, allrows/columns.

THREE mandatory arms per fold, fixed nine fresh processes interleaved:
process-standard, thread-standard, thread-quantile. Both standard controls must
produce EXACTcoefficients/probabilities: detects dispatch changing the actual
model. The extra thread-standard control exposes the incremental quantile cost;
do NOT attribute the combined runtime improvement to quantiles alone. Omit a
fourth process-quantile arm: H41 already established that failure; no repeated
screen. This is a new transport mechanism with predeclared bridge controls.

Both standard arms retain fixed7.1911199996s allowance. Thread-quantile gets
min(7.1911199996,1.25*its fresh PROCESS-standard fullworktime). Read only control
clock for admission, no qualityfeedback. Budget comparison is explicitly against
the existing process dispatcher, not the faster thread-standard reference.
Additionally report quantile/thread-standard runtime ratio without a speedclaim.
Clock includes backend/threadpool setup, representation, one model.fit,
prediction/trace/arrays/resultJSON; executionJSON tinywrite outside workclock
but insideprocessclock. Deduct pre-call setup from the inner model allocation.
One-step/startup overrun still fails measuredbudget, not excused by tailreserve.

Gate: everyartifact valid, allrepresentations/predictions independently audited,
same-backendbridge exact asabove, quantilesactive and>=1candidate clockstop;
meanloss<=.99PROCESScontrol/everyfold<=1.02control, ALLninecells withinallocated
time, summedcandidate<=1.25PROCESScontrol. Convergence reported separately.
Baseline comparisons allTRAIN, not untouched generalization/outer/publicAMLB.

Audit: all37inheritedmanifest and new frozenmanifest first, dependencyhashes,
H41readonlystats/quantiles/softmax reconstruction/callbackcoefs/status/times;
backendlabel and optimizerPID==cellPID iffthreading, recordednativepoolsall8,
paid setup/innerbudget arithmetic, worker/resource limits, processesabsent.
No refits duringaudit. Wholeworker60+5/stage390/external420+5unchanged, despite
ninecells; sequentialoneworker. Timeout/preparationfailure aborts, no retries,
fold/list/ceiling expansion. This protocol admits only these fixed bridge cells.

Preflight different102x5syntheticseed104773: all3actualarms, exactstandardprobs,
inprocessPID/resourceaudit and forgedbackendrejection, badarm/admission checks.
Local2PASS1.28s; host2PASS7.07s retained before commit/hash/main. MainTRAIN not
evaluated before prospectiveadmission. Preserve all oldstages/source/results.

No fullAMLB/FEDOT/defaultadmission. Not arbitrary estimator/backend safety or
hardrealtime guarantee. One multiclass task is essential: no nestedparallelsearch
claim. No subagents, otherhosts, scheduler or VPNchange.
