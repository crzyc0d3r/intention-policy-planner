"""Delete relaxation, bounded shared synthesis and a per-desire BFS baseline."""
from collections import deque
from dataclasses import dataclass
from itertools import combinations, product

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
    ordered = sorted(desires, key=lambda d: d.id)
    for size in range(min(len(ordered), 6), 0, -1):
        yield from sorted(combinations(ordered, size),
                          key=lambda group: (-sum(d.priority for d in group),
                                             tuple(d.id for d in group)))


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
