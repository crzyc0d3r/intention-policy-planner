"""Delete relaxation, bounded shared synthesis and a per-desire BFS baseline."""
import heapq
from collections import deque
from dataclasses import dataclass
from itertools import product

from .domain import Desire, Operation, State, facts
from .program import Attempt, Program, Result, compile_sketch, linearize


@dataclass
class Metrics:
    planner_calls: int = 0
    sketch_candidates: int = 0
    simulated_steps: int = 0
    executed_actions: int = 0
    relinearizations: int = 0
    abandoned_intentions: int = 0
    completed_goals: int = 0
    execution_failures: int = 0


def reachable(desire: Desire, state: State, operations: tuple[Operation, ...]) -> bool:
    """Ignoring deletes overestimates what can become true."""
    closure = state
    while True:
        previous = closure
        for op in operations:
            if op.bind(desire.subject).applicable(closure):
                closure |= facts(desire.subject, *op.adds)
        if closure == previous or desire.goals <= closure:
            return desire.goals <= closure


def subsets(desires):
    """Yield groups by decreasing size, then descending total priority, then IDs.

    Groups are produced lazily by a best-first walk instead of materializing and
    sorting every combination, so the first admissible group is found without
    enumerating all C(n, 6) candidates. The order matches a full stable sort of
    ``itertools.combinations`` over the ID-sorted desires.
    """
    ordered = sorted(desires, key=lambda d: d.id)
    # Rank positions by descending priority, then by position in ID order.
    rank = sorted(range(len(ordered)), key=lambda i: (-ordered[i].priority, i))

    def key(positions):
        indices = tuple(sorted(rank[p] for p in positions))
        return (-sum(ordered[i].priority for i in indices),
                tuple(ordered[i].id for i in indices), indices)

    for size in range(min(len(ordered), 6), 0, -1):
        start = tuple(range(size))
        heap = [(key(start), start)]
        seen = {start}
        while heap:
            (_, _, indices), positions = heapq.heappop(heap)
            yield tuple(ordered[i] for i in indices)
            # Moving one member to the next lower-ranked position never
            # decreases the sort key, so the heap emits groups in key order.
            for j, p in enumerate(positions):
                nxt = p + 1
                if nxt >= len(ordered) or (j + 1 < size and positions[j + 1] == nxt):
                    continue
                child = positions[:j] + (nxt,) + positions[j + 1:]
                if child not in seen:
                    seen.add(child)
                    heapq.heappush(heap, (key(child), child))


@dataclass(frozen=True)
class Solution:
    verdict: str
    desires: tuple[Desire, ...] = ()
    program: Program = ()


def synthesize(desires: list[Desire], state: State, operations: tuple[Operation, ...],
               metrics: Metrics, *, max_length: int = 4, budget: int = 10_000,
               failed: dict[str, set[Attempt]] | None = None) -> Solution:
    """Each candidate starts each instance from the same immutable snapshot."""
    if not 0 <= max_length <= 4 or budget < 0:
        raise ValueError("Invalid sketch length or candidate budget")
    ops = sorted(operations, key=lambda op: op.name)
    tried = 0
    for group in subsets(desires):
        metrics.planner_calls += 1
        for size in range(max_length + 1):
            for sketch in product(ops, repeat=size):
                if tried == budget:
                    return Solution("budget_exhausted")
                tried += 1
                metrics.sketch_candidates += 1
                program = compile_sketch(sketch)
                for desire in group:
                    result = linearize(program, desire, state, (failed or {}).get(desire.id))
                    metrics.simulated_steps += result.steps
                    if result.verdict != "ok":
                        break
                else:
                    return Solution("ok", group, program)
    return Solution("no_sketch")


def bfs(desire: Desire, state: State, operations: tuple[Operation, ...], metrics: Metrics,
        budget: int = 10_000) -> Result:
    """Find a shortest executable action sequence for one ground problem."""
    if budget < 0:
        raise ValueError("Negative expansion budget")
    metrics.planner_calls += 1
    actions = [op.bind(desire.subject) for op in sorted(operations, key=lambda o: o.name)]
    frontier = deque([(state, ())])
    seen = {state}
    expanded = steps = 0
    while frontier:
        current, suffix = frontier.popleft()
        if desire.goals <= current:
            return Result("ok", steps, suffix)
        if expanded >= budget:
            return Result("budget_exhausted", steps)
        expanded += 1
        for action in actions:
            if action.applicable(current):
                after = action.apply(current)
                steps += 1
                metrics.simulated_steps += 1
                if after not in seen:
                    seen.add(after)
                    frontier.append((after, suffix + (action,)))
    return Result("unsolvable", steps)
