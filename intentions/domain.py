"""Ground facts, immutable action schemas and a deterministic simulated world."""
from dataclasses import dataclass, field

Fact = tuple[str, str]  # subject and property
State = frozenset[Fact]


def facts(subject: str, *properties: str) -> State:
    return frozenset((subject, prop) for prop in properties)


@dataclass(frozen=True)
class Operation:
    name: str
    requires: frozenset[str]
    adds: frozenset[str]
    deletes: frozenset[str]
    result: str

    def __post_init__(self):
        for key in ("requires", "adds", "deletes"):
            object.__setattr__(self, key, frozenset(getattr(self, key)))
        if not self.name or self.result not in self.adds or self.adds & self.deletes:
            raise ValueError("Expected a named operation with a result and disjoint effects")

    def bind(self, focus: str) -> "Action":
        return Action(self, focus)


@dataclass(frozen=True)
class Action:
    op: Operation
    focus: str

    def applicable(self, state: State) -> bool:
        return facts(self.focus, *self.op.requires) <= state

    def apply(self, state: State) -> State:
        if not self.applicable(state):
            raise ValueError(f"Missing precondition for {self.op.name} on {self.focus}")
        return (state - facts(self.focus, *self.op.deletes)) | facts(self.focus, *self.op.adds)


@dataclass(frozen=True)
class Desire:
    id: str
    subject: str
    context: State
    goals: State
    priority: int = 0

    def __post_init__(self):
        object.__setattr__(self, "context", frozenset(self.context))
        object.__setattr__(self, "goals", frozenset(self.goals))
        if not self.id or not self.subject or not self.goals:
            raise ValueError("Desire requires ID, subject and goals")


@dataclass(frozen=True)
class Change:
    add: State = frozenset()
    remove: State = frozenset()

    def __post_init__(self):
        object.__setattr__(self, "add", frozenset(self.add))
        object.__setattr__(self, "remove", frozenset(self.remove))
        if self.add & self.remove:
            raise ValueError("Conflicting change")


@dataclass
class World:
    state: State
    events: dict[int, Change] = field(default_factory=dict)
    blocked: frozenset[Action] = frozenset()

    def __post_init__(self):
        self.state = frozenset(self.state)
        self.events = dict(self.events)
        self.blocked = frozenset(self.blocked)

    def observe(self, tick: int) -> State:
        change = self.events.pop(tick, None)
        if change:
            self.state = (self.state - change.remove) | change.add
        return self.state

    def execute(self, action: Action) -> bool:
        if action in self.blocked or not action.applicable(self.state):
            return False
        self.state = action.apply(self.state)
        return True


def transition(name, before, after):
    return Operation(name, {before}, {after}, {before}, after)


REVIEW = transition("review", "raw", "reviewed")
FORMAT = transition("format", "reviewed", "formatted")
ARCHIVE = transition("archive", "formatted", "archived")
DOCUMENT_OPS = (REVIEW, FORMAT, ARCHIVE)


def documents():
    stages = {"A": "raw", "B": "reviewed", "C": "formatted"}
    initial = frozenset().union(*(facts(doc, stage, "requested") for doc, stage in stages.items()))
    desires = tuple(Desire(doc, doc, facts(doc, "requested"), facts(doc, "archived"), 3-i)
                    for i, doc in enumerate(stages))
    return World(initial), desires
