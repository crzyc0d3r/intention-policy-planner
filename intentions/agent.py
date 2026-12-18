"""One action per tick with lazy binding, revalidation and failure memory."""
from dataclasses import asdict, dataclass

from .domain import DOCUMENT_OPS, Desire, World
from .planner import Metrics, bfs, reachable, synthesize
from .program import Attempt, Program, Sequence, linearize


@dataclass
class Intention:
    desire: Desire
    program: Program | None
    failed: set[Attempt]
    suffix: Sequence | None = None


class Agent:
    def __init__(self, world: World, desires, *, shared=True, operations=DOCUMENT_OPS,
                 budget=10_000, max_failures=2):
        self.world = world
        self.operations = tuple(operations)
        self.desires = tuple(sorted(desires, key=lambda d: (-d.priority, d.id)))
        if len({d.id for d in self.desires}) != len(self.desires):
            raise ValueError("Duplicate desire ID")
        if len({op.name for op in self.operations}) != len(self.operations):
            raise ValueError("Operation names must be unique")
        if max_failures < 1 or budget < 0:
            raise ValueError("Invalid failure bound or planning budget")
        self.shared = shared
        self.budget = budget
        self.max_failures = max_failures
        self.failures = {d.id: set() for d in self.desires}
        self.intentions: dict[str, Intention] = {}
        self.metrics = Metrics()
        self.beliefs = world.state
        self.clock = 0
        self.trace = []
        self.status = "running"

    def log(self, event, subject="", detail=""):
        self.trace.append({"tick": self.clock, "event": event, "id": subject, "detail": detail})

    def sense(self):
        self.beliefs = self.world.observe(self.clock)
        self.metrics.completed_goals = sum(d.goals <= self.beliefs for d in self.desires)
        for key, intent in list(self.intentions.items()):
            d = intent.desire
            if d.goals <= self.beliefs:
                self.log("fulfilled", key)
                del self.intentions[key]
            elif not d.context <= self.beliefs:
                self.abandon(intent, "context_lost")

    def capped(self, d):
        return sum(state == self.beliefs for state, _ in self.failures[d.id]) >= self.max_failures

    def plan(self):
        """Start a new commitment round only after previous intentions retire."""
        if self.intentions:
            return
        eligible = []
        for d in self.desires:
            if d.goals <= self.beliefs or not d.context <= self.beliefs:
                continue
            if self.capped(d):
                self.log("failure_limit", d.id)
            elif reachable(d, self.beliefs, self.operations):
                eligible.append(d)
            else:
                self.log("unreachable", d.id)
        if not eligible:
            self.status = "complete" if self.metrics.completed_goals == len(self.desires) else "idle"
            return

        if self.shared:
            solution = synthesize(eligible, self.beliefs, self.operations, self.metrics,
                                  budget=self.budget, failed=self.failures)
            if solution.verdict != "ok":
                self.status = solution.verdict
                return
            for d in solution.desires:
                self.intentions[d.id] = Intention(d, solution.program, self.failures[d.id])
                self.log("commit", d.id)
        else:
            verdict = "unsolvable"
            for d in eligible:
                path = bfs(d, self.beliefs, self.operations, self.metrics, self.budget)
                if path.verdict == "budget_exhausted":
                    verdict = "budget_exhausted"
                if path.verdict == "ok" and (self.beliefs, path.actions) in self.failures[d.id]:
                    if verdict != "budget_exhausted":
                        verdict = "repeated_failure"
                    continue
                if path.verdict == "ok":
                    self.intentions[d.id] = Intention(d, None, self.failures[d.id], path.actions)
                    self.log("commit", d.id)
            if not self.intentions:
                self.status = verdict

    def abandon(self, intent, reason):
        self.metrics.abandoned_intentions += 1
        del self.intentions[intent.desire.id]
        self.log("retire", intent.desire.id, reason)

    def bind(self, intent, retry=False):
        d = intent.desire
        if retry:
            self.log("refresh", d.id)
            if intent.program is not None:
                self.metrics.relinearizations += 1
        if intent.program is not None:
            path = linearize(intent.program, d, self.beliefs, intent.failed)
            self.metrics.simulated_steps += path.steps
        else:
            path = bfs(d, self.beliefs, self.operations, self.metrics, self.budget)
        if path.verdict != "ok" or not path.actions:
            self.abandon(intent, path.verdict)
            return False
        if self.capped(d) or (self.beliefs, path.actions) in intent.failed:
            self.abandon(intent, "repeated_failure")
            return False
        intent.suffix = path.actions
        return True

    def tick(self):
        self.clock += 1
        self.status = "running"
        self.sense()
        self.plan()
        for d in self.desires:
            intent = self.intentions.get(d.id)
            if intent is None:
                continue
            if intent.suffix is None:
                if not self.bind(intent):
                    continue
            elif (not intent.suffix or not intent.suffix[0].applicable(self.beliefs)
                  or (self.shared and (d.subject, intent.suffix[0].op.result) in self.beliefs)
                  or (self.beliefs, intent.suffix) in intent.failed):
                # A disruption invalidates only this intention's remaining suffix.
                self.sense()
                if d.id not in self.intentions or not self.bind(intent, retry=True):
                    continue
            action = intent.suffix[0]
            if self.world.execute(action):
                self.metrics.executed_actions += 1
                self.log("execute", d.id, action.op.name)
                intent.suffix = intent.suffix[1:]
                self.sense()
                if self.metrics.completed_goals == len(self.desires):
                    self.status = "complete"
            else:
                self.log("failed", d.id, action.op.name)
                self.metrics.execution_failures += 1
                intent.failed.add((self.beliefs, intent.suffix))
                self.sense()
                if d.id in self.intentions:
                    self.bind(intent, retry=True)
            break

    def run(self, max_ticks=100):
        if max_ticks < 1:
            raise ValueError("Expected a positive tick limit")
        for _ in range(max_ticks):
            self.tick()
            if self.status != "running":
                break
        else:
            self.status = "tick_limit"
        return {"mode": "shared" if self.shared else "bfs", "status": self.status,
                "ticks": self.clock, "metrics": asdict(self.metrics),
                "trace": [dict(event) for event in self.trace]}
