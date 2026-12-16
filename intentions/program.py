"""A finite instruction set and an isolated interpreter with explicit outcomes."""
from dataclasses import dataclass
from .domain import Action, Desire, Operation, State

Sequence = tuple[Action, ...]
Attempt = tuple[State, Sequence]


@dataclass(frozen=True)
class Guard:
    result: str
    target: int


@dataclass(frozen=True)
class Apply:
    operation: Operation


@dataclass(frozen=True)
class End:
    pass


Program = tuple[Guard | Apply | End, ...]


def compile_sketch(operations: tuple[Operation, ...]) -> Program:
    if len(operations) > 4:
        raise ValueError("At most four operations per sketch")
    instructions = []
    for op in operations:
        instructions.extend((Guard(op.result, len(instructions) + 2), Apply(op)))
    return (*instructions, End())


@dataclass(frozen=True)
class Result:
    verdict: str
    steps: int
    actions: Sequence = ()


def linearize(program: Program, desire: Desire, initial: State,
              failed: set[Attempt] | None = None, limit: int = 32) -> Result:
    """Run without changing the live world. Only a successful END returns actions."""
    for instruction in program:
        if isinstance(instruction, Guard):
            target = instruction.target
            if type(target) is not int or not 0 <= target < len(program):
                return Result("malformed_jump", 0)
        elif not isinstance(instruction, (Apply, End)):
            return Result("malformed_instruction", 0)
    state = initial
    focus = desire.subject
    pc = 0
    actions = []
    visited = set()
    for step in range(limit):
        if pc >= len(program):
            return Result("missing_end", step)
        key = (state, pc, focus)
        if key in visited:
            return Result("loop", step)
        visited.add(key)
        instruction = program[pc]
        pc += 1
        if isinstance(instruction, End):
            if not desire.goals <= state:
                return Result("wrong_end", step + 1)
            sequence = tuple(actions)
            if failed and (initial, sequence) in failed:
                return Result("repeated_failure", step + 1)
            return Result("ok", step + 1, sequence)
        if isinstance(instruction, Guard):
            if (focus, instruction.result) in state:
                pc = instruction.target
        else:
            action = instruction.operation.bind(focus)
            if action.applicable(state):
                state = action.apply(state)
                actions.append(action)
    return Result("step_limit", limit)
