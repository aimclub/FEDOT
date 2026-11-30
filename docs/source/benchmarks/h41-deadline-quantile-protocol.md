# H41: one optimizer pass with an iteration-boundary clock stop

Prospective2026-11-30; follows independently audited H40, not a repetition of its
failed warm-start mechanism. H40 ninefitcalls: candidate iterations118/122/115,
loss1.1368994 versus2.7497417, qualityPASS; cell7.315405/7.168873/7.196274s,
two exceed7.19112 and sumtime1.97795xcontrol, budget/efficiencyFAIL. Continuations
of only18/22/15iterations took1.834251/1.789409/1.574471s. Linear timing admission
was insufficient. These observations do not uniquely identify fixed startup
versus changing iteration cost; no causal decomposition is claimed.

Distinct mechanism: no calibration fit/warm restart/extrapolated iteration cap.
Use the original single-pass sklearn LogisticRegression and SciPy L-BFGS-B's
callback StopIteration to return its latest valid accepted iterate when the
wall clock reaches allocation minus1s. InstalledSciPy1.12.0/sklearn1.6.1:
scipy.optimize._optimize._call_callback_maybe_halt catches StopIteration;
minimize returns status99 and the last coefficients. sklearn retains them and
reports nonconvergence. This is intentional approximate training, not numerical
convergence or evidence that H38 passed. AutoGluon's actual-clock budgeting
inspired H40; this accepted-iterate stop addresses H40's failed extrapolation.

Implementation exists ONLY in NEW diagnostic sources. A scoped
_logistic_regression_path wrapper transports the absolute monotonic deadline
through the existing joblib worker, installs a local minimize callback, then
restores both functions. No installed/package/default/model files modified.
The optimizer function/gradient/data/params remain sklearn's originals, no extra
objective evaluations, no supplied coefficients, no model selection by loss.
Trace optimizer entry/callback times/nit/status/finalcoefficients in each worker.

New deadline-quantile-20261130/Ruthenium. Verify all26H40frozen hashes before
copying retainedfabert7413x800TRAIN/same3foldsplit42/7classes. SameH38fit-only
numeric roles/median/skew>.99/1000normalquantiles/quantileseed104769, same
C1/lbfgs/tol1e-4/maxiter1000/modelseed104735/n_jobs8, no warmstart. No outer data.

Six new processes standard0,quantile0,standard1,quantile1,standard2,quantile2.
Both variants use the callback. Control cell allowance7.1911199996s unchanged.
Candidate allowance=min(7.1911199996,1.25*that fresh control's measured celltime).
Only control CLOCK is read for admission, never labels/probabilities/loss.
These controls are mandatory contemporary measurements for the NEW controller,
not reexecution of any frozen stage. Data preprocessing/calibrationfree fit/
prediction/optimizertrace/compressedarrays charged. Same1s tail reserve; tiny
resultJSON write outside cellclock but inside processclock as H38/H40.

If preprocessing leaves no optimizer budget, FAIL without retry. Callback is
checked after accepted iterations, NOT within a line search or joblib startup;
one step may overrun. Actual measured celloverrun fails the gate, not excused by
the larger safety ceiling. Wholeworker60+5/stage390/external420+5seconds remain
unchanged; one actual trainingworker/eightthreads, sequential; no retries,
newfolds/ceilings/thresholds/additionaltrials.

Gate validity: same frozen H38 read-only rederivation of train-only stats,
quantiles, rows, labels, classprobs and coefficientsoftmax; additionally exact
optimizervector==serialized coefficients, callbackcount==nit, independent
deadline/crossing arithmetic/status99/firstcrossingstop, controlclockbound,
sources/environment/process/resource hashes and absence. No audit refits.
Mechanism gate: activequantiles and >=1candidate clockstop. Predictive gate:
mean candidate<=.99control/everyfold<=1.02control. Efficiency gate also ALLcells
within allocatedtime and sumcandidate<=1.25control. Report convergence separately.

Preflight DISTINCT96x5syntheticseed104772: actual expireddeadline stops at first
accepted iterate and retains finite predictions; ampledeadline preserves EXACT
untimed-control probabilities; read-only independent audit rejects forged stop
metadata; paired allowance ceiling/badclock checks. Local3PASS2.51s (one harmless
feature-name warning); host3PASS11.75s before commit/freeze/main launch.
MainTRAIN never evaluated before prospective admission.

This remains an adaptively explored TRAIN-only mechanism probe, not fullAMLB/
FEDOT integration/nativeCatBoost superiority/independentgeneralization/hard
realtime proof. No defaultpromotion/fullpairadmission. Oldstages/shared/local
model untouched, no subagents/otherhosts/scheduler/VPNchange.
