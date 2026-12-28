"""Distribute independent CV folds within one composition session."""
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from math import fsum

import torch
from golem.core.optimisers.fitness import MultiObjFitness
from golem.core.optimisers.objective.objective import to_fitness
from joblib.externals.loky import ProcessPoolExecutor
from threadpoolctl import threadpool_limits

from fedot.core.optimisers.objective.evaluation_contracts import EvaluationIncomplete, mean_fold_metrics

# Initial preferences for CPU-resident data. A real device and a compatible
# implementation are still required by the ordinary operation resolver.
_NEURAL = frozenset(('tabm', 'tabmreg', 'realmlp', 'realmlpreg', 'ft_transformer', 'ft_transformerreg',
                     'tab_resnet', 'tab_resnetreg', 'torch_mlp', 'torch_mlp_reg'))
# From this size a GPU-preferred fit is assumed much slower on CPU until measured.
LARGE_ROWS = 20000


def preferred_cuda_operations(names, rows):
    eligible = set(_NEURAL)
    if rows >= 4000:
        eligible.update(('rf', 'rfr', 'xgboost', 'xgboostreg'))
    if rows >= 10000:
        eligible.update(('knn', 'knnreg'))
    return frozenset(eligible.intersection(names))


def cpu_may_take_gpu_fold(operations, times, rows):
    """An idle CPU worker may take a queued GPU fold unless the CPU fit is expected to be much slower."""
    if operations & _NEURAL or (rows >= LARGE_ROWS and 'cpu' not in times):
        return False
    return times.get('cpu', 0) <= 2 * times.get('cuda', float('inf'))


@dataclass(frozen=True)
class Fold:
    candidate: int
    index: int
    operations: frozenset[str]


def aggregate_folds(results):
    """Preserve GOLEM's graph and fitness type. A failed fold invalidates the candidate."""
    if not results or not all(results):
        return None
    first = results[0]
    values = mean_fold_metrics(tuple(r.fitness.values for r in results))
    fitness = to_fitness(values, isinstance(first.fitness, MultiObjFitness))
    seconds = fsum(r.metadata['computation_time_in_seconds'] for r in results)
    return replace(first, fitness=fitness, metadata={**first.metadata, 'computation_time_in_seconds': seconds})


def _prepare_worker(gpu_jobs=0):
    torch.set_num_threads(1)
    threadpool_limits(1)
    if gpu_jobs:
        torch.cuda.set_per_process_memory_fraction(1. / gpu_jobs)
        torch.cuda.init()


def _evaluate_fold(dispatcher, evaluator, individual, fold, manifests, operations):
    from fedot.core.optimisers.population import _evaluate_with_extensions

    worker = evaluator.for_fold(fold, operations)
    dispatcher.dispatch(worker.evaluate, dispatcher.timer)
    result = _evaluate_with_extensions(dispatcher.evaluate_single, individual.graph, individual.uid,
                                       manifests, operations)
    outcome = worker.last_outcome
    if operations:
        torch.cuda.empty_cache()
    exhausted = (isinstance(outcome, EvaluationIncomplete)
                 and 'out of memory' in outcome.failure.message.lower())
    return result, exhausted


class FoldScheduler:
    """One bounded queue per device. Keep workers and timing samples across generations."""

    def __init__(self, jobs, gpu_jobs, evaluator):
        self.jobs = jobs
        self.gpu_jobs = gpu_jobs if gpu_jobs and torch.cuda.is_available() else 0
        self.evaluator = evaluator
        self.rows = len(evaluator.parallel_folds.indices[0][0])
        self.cpu = ProcessPoolExecutor(max_workers=jobs, initializer=_prepare_worker)
        self.gpu = None
        self.timings = defaultdict(dict)

    def close(self):
        self.cpu.shutdown()
        if self.gpu is not None:
            self.gpu.shutdown()

    def evaluate(self, dispatcher, candidates, manifests):
        count = len(self.evaluator.parallel_folds.indices)
        cpu, gpu = deque(), deque()
        results = [[None] * count for _ in candidates]
        for i, individual in enumerate(candidates):
            ops = frozenset()
            if self.gpu_jobs:
                names = {str(node.name).split('/')[0] for node in individual.graph.nodes}
                # Placement is per operation type. Respect every explicitly pinned instance.
                pinned = {str(node.name).split('/')[0] for node in individual.graph.nodes
                          if (node.parameters or {}).get('device', 'auto') not in ('auto', None)}
                ops = preferred_cuda_operations(names - pinned, self.rows)
            # Use observed times only when both devices have processed this family.
            times = self.timings[ops]
            prefer_gpu = ops and times.get('cuda', 0) < times.get('cpu', float('inf'))
            queue = gpu if prefer_gpu else cpu
            queue.extend(Fold(i, j, ops) for j in range(count))

        running = {}
        failed = set()

        def submit(queue, executor, device, slots):
            while queue and slots > 0:
                fold = queue[0]
                if fold.candidate in failed:
                    queue.popleft()
                    continue
                if (queue is gpu and device == 'cpu' and self.gpu_jobs
                        and not cpu_may_take_gpu_fold(fold.operations, self.timings[fold.operations], self.rows)):
                    # Do not let a slow CPU fit delay the generation when GPUs are busy.
                    break
                queue.popleft()
                ops = fold.operations if device == 'cuda' else frozenset()
                future = executor.submit(
                    _evaluate_fold, dispatcher, self.evaluator, candidates[fold.candidate], fold.index, manifests, ops)
                running[future] = fold, device
                slots -= 1
            return slots

        while cpu or gpu or running:
            busy_gpu = sum(device == 'cuda' for _, device in running.values())
            if gpu and self.gpu_jobs:
                if self.gpu is None:
                    self.gpu = ProcessPoolExecutor(max_workers=self.gpu_jobs, initializer=_prepare_worker,
                                                   initargs=(self.gpu_jobs,))
                submit(gpu, self.gpu, 'cuda', self.gpu_jobs - busy_gpu)
            available = self.jobs - sum(device == 'cpu' for _, device in running.values())
            idle = submit(cpu, self.cpu, 'cpu', available)
            submit(gpu, self.cpu, 'cpu', idle)
            if not running:
                continue
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                fold, device = running.pop(future)
                try:
                    result, exhausted = future.result()
                except BrokenProcessPool:
                    if device == 'cpu':
                        raise
                    self.gpu_jobs = 0
                    cpu.appendleft(fold)
                    continue
                if not result:
                    if device == 'cuda' and exhausted:
                        self.gpu_jobs = max(0, self.gpu_jobs - 1)
                        cpu.appendleft(fold)
                    else:
                        failed.add(fold.candidate)
                    continue
                results[fold.candidate][fold.index] = result
                if fold.operations:
                    times = self.timings[fold.operations]
                    elapsed = result.metadata['computation_time_in_seconds']
                    times[device] = (times.get(device, elapsed) + elapsed) / 2
        return [aggregate_folds(parts) for parts in results]
