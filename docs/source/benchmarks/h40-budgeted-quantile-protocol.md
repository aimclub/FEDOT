# H40: paid time calibration for skew-normalized logistic regression

Prospective protocol, 2026-11-30. User explicitly requested fitting the quantile
idea into the time limit. H38 remains closed/immutable: its full1000-iteration
candidate failed convergence and the1.25 runtime gate. H40 tests a different
stopping mechanism, not another solver/tolerance/threshold search.

Source: AutoGluon commit64bd5b4b6631da65cadd77860a5b0dbee899f7f3,
tabular/src/autogluon/tabular/models/lr/lr_model.py, lines225-294,
SHA82a8955fb3fef2cde30bfd7f4c784cbe27687e3bb87c4433549e555fd00d879a.
It charges preprocessing, measures100 initial iterations, then estimates the
affordable warm-start continuation. This adaptation uses a1s prediction/artifact
reserve and20% extrapolation safety margin. It keeps the existing1000 maximum.
Warm-start LBFGS restarts optimizer state: no equivalence to uninterrupted LBFGS.

Evidence from H38: quantile preprocessing1.94-2.04s versus standard.48-.64s;
quantile fits8.07-10.15s/1000iterations versus standard4.23-6.01s/81-87iterations.
Most additional cost was fitting. No extra target-based tuning is justified.

Stage budgeted-quantile-20261130 on Ruthenium only. New copies of H38 TRAIN data
and representation code after verifying all17 original manifest hashes.
Raw7413x800frame,784float64+16uint8, sevenclasses. No outer data/OpenML reload.
Three inner folds StratifiedKFold(3,shuffle=True,random_state=42),4942fit/2471valid.
Same fit-only median imputation/float skew>.99/1000normal quantiles/seed104769;
same C1/lbfgs/tol1e-4/modelseed104735/n_jobs8. No labels to representation.

Six fresh worker processes in order standard0,quantile0,standard1,quantile1,
standard2,quantile2. Contemporary standard controls ALSO use the new stopping
policy, so these are H40 controls, not repetitions of the H38 full-iteration
screen. No adaptation from validation scores, no repeats/extra cells/extensions.

Identical fixed per-cell allowance for both variants:
1.25*17.258687999099493/3 =7.191119999624789s. This is a historical-reference
allowance, not a future-speed guarantee or observed API remaining clock.
Clock begins before preprocessing, includes calibration, optional continuation,
prediction and compressed arrays. Tiny resultJSON write is outside that measured
cell clock as in H38; process clocks include it and import/cleanup overhead.
Preprocessing must leave1s reserve. First fit at most100iterations. If converged,
return immediately. Otherwise once only:
extra=max(0,min(1000-used,floor(.8*(budget-1-elapsed)*used/calibration_seconds)-1)).
Nonpositive remainder gives no continuation. Initial fit and model restarts are
fully charged. No iteration increase above1000; no tolerance relaxation.

This is a measured-budget controller, NOT hard realtime cancellation inside
sklearn. An initial fit/continuation can exceed its estimate: that is retained
as a negative budget result, never hidden by the separate45s safety ceiling.
Wholeworker60+max5killgrace/stage390/external420+5seconds, unchanged H38 safety
ceilings; one sequential trainingworker/eightthreads. Timeout aborts, no retry.

Independent audit first verifies frozen manifest, then rederives train-only
feature stats/quantiles and validation softmax from saved coefficients (no fits
or model.predict). Check exact split/targets/classes, normalized probabilities,
metadata/warnings/iteration accounting, independent continuation arithmetic,
NPZ/source hashes, measured budgets/processes and environment.

Separate gates: valid artifacts; active quantiles; predictive quality mean
candidate<=.99contemporarycontrol AND everyfold<=1.02control; ALL measured cells
within7.19112s; summed candidate celltime<=1.25contemporarycontrol. Main success
requires all these. Report convergence separately: deliberately truncated
models can pass this NEW bounded-prediction gate but do not satisfy H38's old
convergence gate. Both positive and negative outcomes retained without revision.

Preflight uses distinct synthetic90x6seed104771, not mainfabert; paid-admission
arithmetic boundaries, real tiny fits/readonly probability reconstruction and
timing/coefficient corruption rejection. Local5PASS9.63s; host5PASS11.94s recorded
before commit/freeze/main launch. Preserve all preflight artifacts.

No fullAMLB/FEDOT API/nativeCatBoost superiority/generalization/hard-deadline
claim. TRAIN has been explored adaptively. No shared/default/localmodel changes,
no otherhosts/subagents/scheduler/VPNchange. Further integration needs distinct
mechanism evidence and a new prospective contract; no automatic fullpair.
