# H43 Copper: continue194 never-started jobs after a derived-cache repair

This supplements h43-continuation-protocol-20261209.md under the same explicit
user authorization to delete caches and continue. Ruthenium/Dysprosium are
already running and their frozen stages remain untouched. Copper's first
continuation stopped after ONE job, bank-marketing fold2 baseline, failed in
OpenML input loading BEFORE the framework child/Fedot.fit. Parent24.299160s,
exit0 but invalid benchmark;0model fits inferred from traceback/control flow,
not an instrumented fit counter. Cache empty and removed; all1561manifest
entries verified after failure; processes absent. Do not retry this job.

Concrete storage evidence: one existing derived dataset_1461.pkl.py3 returned
EDQUOT on O_WRONLY open WITHOUT truncation, although a new3MiB neighboring file
could be written/fsynced.26 dataset-derived pickle caches checked, only this
one failed; the others opened without mutation. Exact kernel/NFS cause is not
proven. The raw Parquet and original model/benchmark artifacts were intact.
Deleted only that authorized derivative, then reconstructed it using installed
OpenML from the existing Parquet, network prohibited, no model fit, no metrics
or split/label-based decision. Reconstructed2037531bytes and SHA256 exactly
equal the pre-removal cached file:
26766820df2b73b3f500e1528910afb5ef1e8c7483d26d1227d21232f03d6de0.
Raw Parquet SHA unchanged:
8a8bc2a12d8151da589f24d01e990a3690fc4259727a9797a24be4ae748b056c.
Write-open succeeds on the reconstructed file. No data/model change claimed.

NEW stage quantile-full-continuation-copper-v2-20261209 copies all1508 original
runtime entries unchanged. Runner adds a list of prior stages to exclusion:
verify BOTH prior manifests, derive194 jobs from the same original260-job
shard, exclude every existing directory in both prior stages, validate exact
frozen list. Preserve original order, seeds, flags, budgets and cache cleanup.
No retries/forced graphs/new hyperparameters/outer adaptation. The failed
bank-marketing job stays unavailable in the eventual780-entry report.

Preflight before launch: same pure filesystem/queue tests with an added
multiple-prior-stage exclusion check and mocked subprocess lifecycle; no
training. Verify every existing derived dataset pickle permits write-open,
without truncation, plus new temporary file write/fsync/unlink. Commit/push
this protocol and revised runner/tests before freezing and launch. The
previous STARTED runner/source is not patched. A further infrastructure
failure stops immediately and needs diagnosis, never an automatic retry.
