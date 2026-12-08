# H43 storage-only continuation after explicit cache-deletion authorization

User2026-12-09: delete caches and continue experiments. This is completion of
the previously fixed780-job protocol, not a new quality hypothesis or retry.
Only498 jobs with NO original job directory may run: Ruthenium165, Copper195,
Dysprosium138. The282 existing directories remain excluded, including22 failed
jobs and3 prelaunch interruptions. Keep the original host, task/fold/arm order,
seed104729+fold, runtime code,1h8c/API3240 and3900+5 external guard unchanged.
No selection based on outer labels/scores. Report old failures/missingness in
the eventual comparison; do not disguise the reduced evaluable population.

All original stage manifests were verified before cleaning. Enumerated exactly
282 exclusive jobs/*/cache directories, checked containment, no symlinks or
mount crossings, and zero active framework/optimizer workers. Retained local
file inventory before removal. After removal verified every original manifest
and identical paths/sizes/mtime of all remaining regular files. Deleted cache
allocated bytes287347113984 (~267.6GiB). Runtime/results/predictions/logs/history,
preflight evidence and older experiments remain. Cleanup timestamps are UTC
2026-12-08T21:22:03/17/26Z (December9 local Moscow date).

New stage on each host: quantile-full-continuation-20261209. Copy all1508 common
runtime-manifest entries byte-for-byte; only ADD continuation runner/tests and
provenance. No model/core/vendor/adapter/default changes. Existing interpreter
symlink only; no dependency installation. Previous manifests still verify after
authorized cache deletion because per-job caches were never frozen source files.

The new runner derives jobs from the original frozen plan, excludes EVERY
existing original job directory, and checks equality against a frozen explicit
remaining list. A new stage STARTED is exclusive; no restart/retry logic. Same
host lock and one8-thread trainingworker/host. Before each launch verify sources
and absence of benchmark/framework workers; also check inherited PYTHONPATH to
detect orphan optimizer processes. Only named PYTHONPATH inspected for this
check; never print process environments. No scheduler/subagents/VPN changes.

After the benchmark process exits and basic score/resource validation records
COMPLETE/FAILED, check no stage workers remain, write cache inventory, remove
only that run's cache, record CACHE_REMOVED and append progress. Cache remains
enabled throughout composition/training and is never shared between runs, so
post-exit cleanup changes retention only. No predictions/models/results deleted.
Fail closed on linked/special cache entries. Recognized quota/no-space/SQLite
locking or other infrastructure failure stops immediately, preserving failure
and evidence; it does not continue burning later jobs. Model failures remain
explicit. No automatic budget increase or fallback model fit.

Preflight: pure queue selection and cleanup contracts; POSIX link rejection;
mocked subprocess lifecycle proves cleanup only after worker exit and result
validation, prediction retention, immediate storage-error stop/no retry. These
are runner tests only, no additional model fits or repeated OpenML jobs. Commit
and push this protocol, runner and tests BEFORE manifest freeze/main launch.

After launch record actual child PID, isolated parent/child PYTHONPATH and no
overlay. After terminal: original/new manifests first, independent read-only
artifact audit, process absence, aggregate original+continuation with all780
planned entries and explicit unavailable results. No default promotion or new
quality-adaptive proposal from these outer results.
