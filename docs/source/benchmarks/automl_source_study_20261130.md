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

## H38 COMPLETE/audited: fixed proposal fails admission

Prospectivefbd94aaa pushed before launch. STARTED2026-11-29T22:10:45Z,
COMPLETE22:12:06Z (2026-11-30 local Moscow). All17frozen hashes verified FIRST,
then separate framework read-only audit EXACT exceptstage_seconds; processes
absent, suiteexit0/no timeout, stage81.458872s/process106.508277s.
Manifest `5aadfa9ca7529118c5972d5e656210b27790555be3c0a1b9a1d1c459ee932793`;
driver `6f360c6850dc82379d90fdfad153d321d1108fb841d240ca7d947328b9edc93b`;
protocol `a0be7f189396f6d8987fd06b82b1214277b762c64fbf24137d627531844a04cc`;
audit `1f8195202078a485c1d9fba6a758f48d040119521d37ef318acd73e115f226ae`,
exact localcopy h38-skew-quantile-audit.json.

Six real model fits, valid probabilities and independent reconstruction PASS.
Standard losses2.5957345371/2.9520435619/2.7014469814, mean2.7497416934;
quantile2.2860062623/2.4820915088/2.2148769244, mean2.3276582318
(15.3499% lower). Eachfold loss improves, but candidate selects780/776/778float
features and reaches1000iterations in allthree; baseline converges87/87/81.
Measured cell times sum17.258688s versus33.457129s, ratio1.938567>1.25.
Thus overall quality gate (which includes convergence) and efficiency gate FAIL.
These direct linear models are not old FEDOT CV models; don't compare their
scores causally to old CatBoost pipelines. No default/AMLBfullpair admission.
Close this exactquantileproposal: no moreiterations, threshold tuning, solver
swap or fold additions. Lower loss alone does not establish an efficient model.

## H39 prospective: model-based zero-gain pruning with charged selector cost

The H38 result changes almost every floatfeature but adds cost and fails to
converge. Move to a different mechanism and the retained tree model: discard
features never used by a trained selector. H37 already showed661used features;
this is supervised model-based pruning of139columns, not the closed sixconstant
cleanup. No reinterpretation of H37 as an admitted feature-selection experiment.

LightAutoML pinned2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a:
[ImportanceCutoffSelector](https://github.com/sb-ai-lab/LightAutoML/blob/2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a/lightautoml/pipelines/selection/importance_based.py#L41)
uses model importance strictly above cutoff (default0); preset get_selector
selects aGBM/importance method when selectionmode>0 and sets feature_fraction1.
This is conditional preset behavior, not a claim all runs activate it.
importance_based.py SHA
`50309897cba6d64bb6b574e0fd433d20bfe9244ff02d2137e2f60864510c2f8a`;
selection/base.py SHA
`4c1027435a1a0b2f4a0ff176562561da2184151db64dc1a37d5e3a8d3c62bea7`.
New helper keeps original feature order and rejects allzeroimportance rather
than adopting upstream's one-feature fallback. No copied implementation/deps.

Stage `importance-pruning-20261130`, one worker/Ruthenium. Reuse H37 immutable
4942fit/2471validation split42 TRAIN-only selector model and recorded row IDs,
not validation labels/scores for selecting features. All18source hashes checked;
selector Booster SHA
`2d2c9f7de22d2a047fe21b30650cc94d552f12e4292261f72d01a6d0a42ae8b5`
bound to retained semantic audit
`cdcd4a2a7aa37929561256bab60b908b0e1f593884a9172273a1873ae04e0dd2`.
No selector refit needed for the screen; its cost is nevertheless charged below.
Same rawTRAIN/targets/class order, exact original constructor settings fromH37:
fixed100rounds/LGBM/minchildweight1/n_jobs8/modelseed104735/noeval/one21.6s callback.

Four new actual fits in ABBA order a0/b0/b1/a1, fresh processes. A=800columns,
B=positivegain661columns; no changes to rows/targets/parameters/ceilings. These
are mandatory controls/repeats of a NEW model-importance timing contrast, not a
repeat of the H37 constant-pruning screen. Stop execution failures; never use
observed score to add features or alter cutoff. Predict same2471TRAINvalidation
rows; preserve probabilities/modeldumps/iteration/callback/timing/process data.

Gates: allfour valid100round/700treefits, within-variant exact probabilities,
freshA exactlymatchesretainedH37baseline, independently paired rows/classes,
candidate loss<=1.01baseline. Efficiency additionally medianBwork<=.9medianAwork
AND chargedselector+5*medianBwork<=5*medianAwork. Work includes feature slicing,
fit and predict; processes/imports measured separately. Charge selector as the
MAX of freshAwork plus MAX model-load/selection time; don't use free historical
time. Five downstream fits is the prospective native+four-proposal workload,
not new actual quality-search trials. Report break-even count as arithmetic,
never use it to extend the workload. Single ABBA is bounded evidence, not a
statistical speedup or future search runtime guarantee.

Perfit21.6s, wholeworker40s+max5killgrace, stage180/external210+5. Four sequential
8threadworkers, no retries/extensions/parameter list/folds/fulljob. Code/data/
model/reference/protocol hashes freeze after prospective commitpush. Independent
audit sums tree split gains by feature name (separate from feature_importance),
checks selector lineage, freshmodels/NPZ/constructor/callback/work arithmetic and
probability loss; verify manifestFIRST and actualprocessabsence afterward.

Local2PASS.60s/host2PASS4.66s: distinct120-row seed104771/fourround models,
strictpositivegain/schema validation, selector excludesconstants, validation
label changes cannot change fittedmodel probabilities. Preflight retained.
MainrealTRAINABBA not run before this prospective admission. Positive gate would
still require a separate actualFEDOT/AMLBintegration protocol; no automaticfullpair.

## H39 COMPLETE/audited: input shrinks, paid short-workload gate fails

Prospective70a456db pushed before launch. STARTED2026-11-29T22:18:58Z,
COMPLETE22:19:31Z (Nov30 Moscow); stage32.915337s/process37.413341s, exit0,
no timeout. All24manifest hashes FIRST verified, then separate framework-Python
read-only audit EXACT excludingstage_seconds; actualprocesses absent.
Manifest `92c699661f6450602a338954d11f43803bb1c51de69356e77bf8b5eacac441bb`;
driver `b8566a61c20b9db8d6eb85935ed531a1ad3202bbc5bb695b9cfea095c120c594`;
protocol `95345c01e94f77f96bf27cd15d16ca236ef142c50c36e0181adf624c122dfa3f`;
audit `8a5feafba97ca544c64bb512d3aa4190912e54dfc7261d36b94ca30048721d93`.
Exact localcopy h39-importance-pruning-audit.json; mainstage/sources unchanged.

Allfour100round/700treefits valid;800->661features,139dropped (17.375%).
All validation probabilities EXACT across A/B/repeats/retainedH37baseline,
loss0.9201189122864996 on2471TRAINvalidation rows. Quality guard PASS.
ABBA measured work seconds1.935728/1.712835/1.665639/1.739061;
baseline median1.837394, candidate1.689237, ratio0.919365 (8.0635% reduction).
This misses the predeclared10% work-reduction gate. Charged selector2.099836s;
five-fit projection baseline9.186972s versus candidate10.546020s (+14.7932%).
Break-even15 downstream fits is arithmetic only; no such fits were launched.
Thus efficiency gate FAIL despite smaller feature matrix and preserved quality.
No statistical speed claim, free selector assumption, new cutoff/longer workload
or full-AMLB/default admission. These are direct TRAIN model probes, not full
AMLB end-to-end results or independent-generalization validation.

## Follow-up implemented: explicit paid-selector admission guard

Distinct operational lesson: reduced per-fit cost does not imply reduced total
budget when a selector needs training. Added pure experimental helper
paid_selection_admission.py: explicit fixed downstream count, finite positive
modelcosts/nonnegative selector+remainingcost, require>=10% measured work reduction,
selector amortization inside that count, and total within remaining budget.
Reject unknown/NaN/invalid costs. It does not change runtime/defaults, dynamically
grow the workload, inspect labels or guarantee future runtime.
Seven local unit contracts PASS .02s, covering fast fits with unamortized selector,
insufficient remaining budget, exact affordability boundary, malformed costs.
Applied to hash-bound H39 audit without new fits/predictions: DECLINE.
h39-paid-selection-decision.json records the posthoc arithmetic and input SHA.
Its remaining_seconds is an explicitly equal-baseline comparison allowance
(9.186972s), NOT an observed remaining API clock. This is a decision check, not
another prospective dataset-quality experiment or an H40 main stage.

Both source ideas were implemented and empirically screened before any expensive
full benchmark. The measured gates do not justify a new full AMLB pair or more
training on these proposals; they remain closed. Future distinct mechanisms need
fresh source/execution evidence and their own prospective protocol, rather than
modifying thresholds or adding trials until a favourable outcome appears.
Ten main model fits total (sixH38/fourH39), plus separately recorded tiny preflights.
All3campaign reports updated. No shared/deployed/default/localmodel/PR1467 changes,
no subagents/otherhost workloads, no scheduler recreation, VPNstilldisabled.

New h38-h39-efficiency-20261130.html previewed at736/360px in light/dark themes,
all labels/marks visible and no console errors, then html_render. H38 threefold
TRAIN quality/time and H39 one-split five-fit cost projection labelled separately;
no old charts repeated and no TRAIN/public-outer comparison.
## User-requested time-budget follow-up: H40-H42

AutoGluon paid100iteration/warm-start scheduling was implemented in H40 but
failed actual time gates. H41 accepted-iteration stopping exposed dispatch
latency; H42 scoped threading for ONE multiclass task removed it and passed
all predeclared TRAIN gates. Exact three-arm controls separate dispatcher
savings from quantile cost. Detailed sources, failed stages, budgets, audit
hashes and limits: quantile_budget_findings_20261130.md and H40/H41/H42
prospective protocols. No upstream runtime copied/installed or defaults changed.
