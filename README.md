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

![The planner revisits document states after each action and refreshes stale plans before reuse.](docs/architecture.svg)

- **Beliefs.** Every snapshot is an immutable set of subject/property pairs. A successful operation consumes one stage and produces the next. Requests are independent context facts.
- **Desires.** Each desire has a stable ID, a subject, a priority and two conjunctions of facts for applicability and success. A forward closure that ignores deletes can rule out unreachable goals. Passing this filter still requires an actual plan.
- **Commitment.** With no active intentions, try groups of at most six desires by decreasing size, then descending total priority, then ascending IDs. Search sketches from zero through four operations, breaking ties lexically. In a sketch, a conditional jump skips an operation with a known result. Other inapplicable actions have no effect. Every instance must reach its own goal at END in a separate simulation from the original snapshot.
- **Execution.** Intentions share an immutable program. Each retains its own unexecuted suffix. If the world changes, the interpreter can reconstruct that suffix from the same program. Failed belief/sequence pairs remain excluded across planning rounds. A failure consumes a tick. Lower-priority siblings remain available when an intention retires.
- **Bounds.** The default limits are 10,000 sketches per round, 32 instructions per interpretation, two distinct failed suffixes per desire and belief snapshot, and 100 ticks. BFS uses a separate limit of 10,000 state expansions per call. The interpreter rejects malformed jumps and revisited state/counter/focus triples. `budget_exhausted` means the search was cut short. `no_sketch` means the restricted candidate space yielded no admissible program. Neither proves impossibility outside that space.

## Practical Use Cases

Two offline scenarios apply the planner to operational record pipelines. Each one builds facts, operations and desires from validated input records, then runs the repository's `Agent` (shared mode and BFS mode) on identical scripted observations. To support larger backlogs without altering commitment order, `intentions/planner.py` now generates candidate subsets lazily in a best-first walk instead of sorting all combinations up front.

~~~sh
python -m use_cases
python -m use_cases --json
python -m use_cases --only patch_runbook
~~~

### Warehouse partition backfill

`use_cases/partition_backfill.py` brings daily table partitions to `published` through three operations that combine non-destructive auditing with conjunctive preconditions: `audit` requires `landed` and adds `audited` without removing `landed` (so pre-audited partitions rely on the program's `Guard` instruction to skip re-auditing), `compact` requires both `landed` and `audited`, and `publish` requires both `compacted` and `audited`. The default fixture includes a quarantined partition that no job operation can recover, one already-published partition, and one outside the backfill window. An operator compacts 2026-11-08 at tick 2, publishes 2026-11-06 at tick 4 and withdraws 2026-11-04 at tick 6.

Both re-sensing agents (`shared` and `per_record_bfs`) reach the same published set and differ in planner call count and simulated work. A third strategy, `frozen_replay`, models a naive non-idempotent runner that precomputes one BFS plan per partition and replays it without re-sensing or goal-state pre-checks; a failed step aborts that partition and the runner keeps acting on withdrawn partitions. Scripted events that arrive after a strategy stops are still applied, so all three end at the same observation horizon.

| Strategy | Planning calls | Actions executed | Failed actions | Actions after withdrawal | Scheduled partitions published |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared | 1 | 8 | 0 | 0 | 6 of 7 |
| Per-partition BFS | 7 | 8 | 0 | 0 | 6 of 7 |
| Frozen plan replay | 6 | 10 | 2 | 3 | 5 of 7 |

The shared agent commits to six partitions with one guarded program. After the external compaction it refreshes the suffix for 2026-11-08 and publishes it directly. The frozen plan fails on the stale `compact` step, so that partition stays unpublished. Both re-sensing agents leave only the quarantined partition unpublished.

### Fleet patch runbook

`use_cases/patch_runbook.py` drains, patches and restores hosts in a maintenance window. One host cannot reach the package mirror, so its `patch` action always fails. A `reimage` operation also reaches `patched` from `drained`. The shared planner records each failed belief/suffix pair, retires the stuck intention so other hosts keep moving, and on a later commitment round skips the failing sketch to pick the `reimage` route (primary-vs-fallback order relies on lexical operation order, `"patch" < "reimage"`). The repository's built-in `per_host_bfs` baseline strands the broken host specifically because `intentions.planner.bfs()` does not take a failed-attempt exclusion set, so it keeps returning the same shortest path.

| Strategy | Planning calls | Actions executed | Execution failures | Hosts restored | Stranded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared | 3 | 12 | 2 | 5 of 6 | 0 |
| Per-host BFS | 9 | 10 | 2 | 4 of 6 | 1 |

The sixth in-window host is quarantined and filtered as unreachable. The trade-offs of shared synthesis are reported, not hidden: failure memory is keyed on the whole belief snapshot, so healthy hosts progressing can reset the snapshot and let broken hosts fail more than twice in larger fleets; a shared fallback program reroutes every host in its group, which reimages some healthy hosts (tracked in `reimaged_without_broken_patch` and quantified below); and with `fallback=False`, the single-host default fixture strands only the broken host, whereas on larger fleets where six or more unrecoverable hosts accumulate, `synthesize()` can exhaust its 10,000-sketch budget and halt before reaching remaining healthy hosts.

## Benchmarks

~~~sh
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 30 --seed 7
~~~

Each scenario runs at three seeded workload sizes. Validation and world construction happen before the timed loop, each timed call gets a fresh world, and `time.perf_counter` measures wall-clock time. Peak memory comes from a separate `tracemalloc` pass (`peak_memory_kb` in KiB). `--json` also reports `p50_ms`, `ops_per_sec` and `peak_memory_kb` for every strategy and scale. The harness raises an error if the two agents disagree on the published set, if frozen replay ever publishes more, or if host accounting does not add up.

Measured on Windows with Python 3.13.9, `--runs 20 --seed 2026` (the legacy full-sort subset comparison is capped at 5 runs). Timings vary by machine. Outcome columns are deterministic.

| Scenario | Size | Shared mean / p95 (ms) | Baseline mean / p95 (ms) | Outcome: shared vs baseline |
| --- | ---: | ---: | ---: | --- |
| Partition backfill | 12 | 0.57 / 0.59 | BFS 0.34 / 0.36; frozen 0.22 / 0.23 | published 9 / 9 / 8; 1 relinearization; frozen 2 failed, 2 after withdrawal |
| Partition backfill | 36 | 1.40 / 1.42 | BFS 0.89 / 0.90; frozen 0.52 / 0.53 | published 28 / 28 / 23; 3 relinearizations; frozen 8 failed, 3 after withdrawal |
| Partition backfill | 120 | 18.41 / 18.79 | BFS 10.49 / 10.65; frozen 5.06 / 5.13 | published 97 / 97 / 81; 10 relinearizations; frozen 21 failed, 22 after withdrawal |
| Patch runbook | 12 | 0.95 / 0.97 | BFS 0.45 / 0.47 | 0 broken hosts; restored 10 vs 10 |
| Patch runbook | 48 | 7.26 / 7.31 | BFS 3.87 / 3.91 | 5 broken; restored 45 vs 40; failures 11 vs 10; 3 healthy reimaged |
| Patch runbook | 120 | 35.96 / 36.40 | BFS 15.02 / 15.11 | 16 broken; restored 109 vs 93; failures 60 vs 32; 5 healthy reimaged |

Shared synthesis costs roughly twice the CPU time of per-record BFS here. Its advantages are fewer planning calls, robustness to external changes and recovery through alternative routes, not speed.

Subset ordering is also benchmarked. For the first 20 groups from 24 records, the lazy `planner.subsets` walk takes 0.102 ms with a 14.7 KiB peak across 20 runs, compared with 174.3 ms and a 36.95 MiB (37,833 KiB) peak across 5 capped runs for the previous full sort. The order is checked to be identical.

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
| `tests/test_use_cases.py` | Checks scenario outcomes, input validation, copy isolation, determinism, subset order and the benchmark harness. |
| `use_cases/__init__.py` | Registers the practical scenarios and runs them together. |
| `use_cases/__main__.py` | Prints scenario summaries or JSON. |
| `use_cases/_validation.py` | Holds the strict input checks shared by the scenarios. |
| `use_cases/partition_backfill.py` | Backfills table partitions under operator changes and compares three strategies. |
| `use_cases/patch_runbook.py` | Patches a fleet with a broken tool path and a reimage fallback. |
| `benchmarks/__init__.py` | Marks the benchmark package. |
| `benchmarks/bench_use_cases.py` | Times the scenarios at several sizes and reports outcome metrics. |

## Source and scope

[Generalised BDI Planning, AAMAS 2025](https://www.ifaamas.org/Proceedings/aamas2025/pdfs/p1483.pdf), sections 2.2 and 3.3 and Algorithms 1–2, motivates joint planning, intention filtering and late linearization. This implementation substitutes bounded, exhaustive guarded-sketch search for BFGP++. The document workflow, failure limits and scripted observations are local examples. The results describe these fixtures only.
