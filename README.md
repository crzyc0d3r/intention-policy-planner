# Intention policy planner

Three documents need archiving. One is raw, another has already been reviewed, and a third is formatted. A belief–desire–intention (BDI) agent synthesizes a single procedure from these starting states. It binds the procedure to a document only when that document gets a turn. This lets the agent use the latest observations and skip work another actor has already finished.

## Quickstart

Run from the project root with Python 3.10 or later. The simulator uses standard-library modules only. No installation, network access, model or API key is needed.

~~~sh
python -m intentions
python -m intentions --disrupt
python -m intentions --disrupt --json
python -m unittest discover -s tests -v
~~~

The default comparison runs both strategies in fresh worlds. Use `--json` for every decision, including commitments, failures and discarded intentions. The disruption fixture formats document A externally at the start of tick 2. The agent observes that the review precondition for formatting has been consumed and archives A immediately.

| Scenario | Planner | Planning calls | Actions executed | Goals reached |
| --- | --- | ---: | ---: | ---: |
| Ordinary | Shared | 1 | 6 | 3 |
| Ordinary | Per-desire BFS | 3 | 6 | 3 |
| External formatting | Shared | 1 | 5 | 3 |
| External formatting | Per-desire BFS | 4 | 5 | 3 |

### Reading the counters

A shared call searches for one sketch for one subset of desires. In the ordinary case it checks 35 candidates. An independent call performs one breadth-first search (BFS). The shared planner counts interpreter instructions during candidate validation and binding, while BFS counts simulated transitions. A successful real action increments only the execution counter. Call counts describe sharing and provide no evidence of a runtime advantage.

## Reasoning cycle

```mermaid
flowchart TD
    A["Observe document states"] --> B["Retire finished or irrelevant intentions"]
    B --> C{"Commitments left?"}
    C -- No --> D["Filter and plan"]
    D -- No plan --> X["Report outcome"]
    D -- Found --> E["Select by priority and ID"]
    C -- Yes --> E
    E --> F["Bind or revalidate remaining steps"]
    F -- Valid --> G["Try one action"]
    F -- Stale --> H["Refresh and bind again"]
    H -- Valid --> G
    H -- Invalid --> I["Retire this intention"]
    G -- Failed --> J["Remember failure and retry binding"]
    G -- Success --> K["Advance this document"]
    I --> A
    J --> A
    K --> A
```

- **Beliefs.** Every snapshot is an immutable set of subject/property pairs. A successful operation consumes one stage and produces the next. Requests are independent context facts.
- **Desires.** Each desire has a stable ID, a subject, a priority and two conjunctions of facts for applicability and success. A forward closure that ignores deletes can rule out unreachable goals. Passing this filter still requires an actual plan.
- **Commitment.** With no active intentions, try groups of at most six desires by decreasing size, then descending total priority, then ascending IDs. Search sketches from zero through four operations, breaking ties lexically. In a sketch, a conditional jump skips an operation with a known result. Other inapplicable actions have no effect. Every instance must reach its own goal at END in a separate simulation from the original snapshot.
- **Execution.** Intentions share an immutable program. Each retains its own unexecuted suffix. If the world changes, the interpreter can reconstruct that suffix from the same program. Failed belief/sequence pairs remain excluded across planning rounds. A failure consumes a tick. Lower-priority siblings remain available when an intention retires.
- **Bounds.** The default limits are 10,000 sketches per round, 32 instructions per interpretation, two distinct failed suffixes per desire and belief snapshot, and 100 ticks. BFS uses a separate limit of 10,000 state expansions per call. The interpreter rejects malformed jumps and revisited state/counter/focus triples. `budget_exhausted` means the search was cut short. `no_sketch` means the restricted candidate space yielded no admissible program. Neither proves impossibility outside that space.

## Code map

| File | Role |
| --- | --- |
| `intentions/__init__.py` | Identifies the package. |
| `intentions/domain.py` | Defines facts, operations, desires, changes and the simulated world. |
| `intentions/program.py` | Compiles guarded instructions and evaluates them in isolation. |
| `intentions/planner.py` | Filters goals, orders subsets, synthesizes sketches, runs BFS and records metrics. |
| `intentions/agent.py` | Manages intention lifetimes, selection, failure memory, retries and the event trace. |
| `intentions/__main__.py` | Runs the two strategies against matched scenarios and renders text or JSON. |
| `tests/test_program.py` | Exercises binding, control flow, failure identity and preconditions. |
| `tests/test_planner.py` | Checks subset ordering, candidate selection, search limits and BFS paths. |
| `tests/test_agent.py` | Checks the comparison, external changes, independent progress and repeated failures. |

## Source and scope

[Generalised BDI Planning, AAMAS 2025](https://www.ifaamas.org/Proceedings/aamas2025/pdfs/p1483.pdf), sections 2.2 and 3.3 and Algorithms 1–2, motivates joint planning, intention filtering and late linearization. This implementation substitutes bounded, exhaustive guarded-sketch search for BFGP++. The document workflow, failure limits and scripted observations are local examples. The results describe these fixtures only.
