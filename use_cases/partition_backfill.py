"""Warehouse partition backfill where an operator finishes some work out of band.

A nightly job must bring daily table partitions to ``published`` through three
operations that combine non-destructive auditing with conjunctive preconditions:

* ``audit`` requires ``landed``, adds ``audited`` and leaves ``landed`` intact.
  Because ``audit`` stays applicable after it succeeds, a shared program relies
  on its ``Guard("audited", ...)`` instruction to skip repeating the check on
  pre-audited partitions.
* ``compact`` requires both ``landed`` and ``audited``, consumes ``landed`` and
  adds ``compacted``.
* ``publish`` requires both ``compacted`` and ``audited``, consumes
  ``compacted`` and adds ``published``.

Partitions start across these stages; one is ``quarantined`` (no job operation
can recover it), one is already ``published``, and one sits outside the
backfill window. While the job runs, an operator manually compacts, publishes
or unschedules partitions.

Three strategies see identical scripted observations:

* ``shared`` - the repository's BDI agent synthesizes one guarded program for
  up to six partitions and binds it lazily when each partition gets a turn,
  re-linearizing when the cached next step goes stale.
* ``per_record_bfs`` - the same agent with one breadth-first search per
  partition. Both re-sensing agents reach the same published set; they differ
  in planner call count and simulated work.
* ``frozen_replay`` - a naive non-idempotent job runner that precomputes one
  BFS plan per partition and replays it without re-sensing or goal-state
  pre-checks; a failed step aborts that partition and the runner keeps acting
  on withdrawn partitions.
"""
from dataclasses import dataclass
from datetime import date, timedelta
import random

from intentions.agent import Agent
from intentions.domain import Change, Desire, Operation, World, facts
from intentions.planner import Metrics, bfs, reachable

from ._validation import (require_bool, require_choice, require_id, require_int,
                          require_record, require_sequence, require_unique)

SLUG = "partition_backfill"
TITLE = "Warehouse partition backfill with out-of-band operator fixes"
SUMMARY = ("Backfill daily table partitions using non-destructive auditing and conjunctive "
           "compact/publish preconditions while an operator compacts, publishes or withdraws "
           "partitions mid-run, comparing late-bound shared programs, per-partition BFS and "
           "frozen precomputed replay.")

AUDIT = Operation("audit", {"landed"}, {"audited"}, set(), "audited")
COMPACT = Operation("compact", {"landed", "audited"}, {"compacted"}, {"landed"}, "compacted")
PUBLISH = Operation("publish", {"compacted", "audited"}, {"published"}, {"compacted"}, "published")
OPERATIONS = (AUDIT, COMPACT, PUBLISH)
PIPELINE = ("landed", "audited", "compacted", "published")
STAGES = PIPELINE + ("quarantined",)
STAGE_FACTS = {
    "landed": ("landed",),
    "audited": ("landed", "audited"),
    "compacted": ("compacted", "audited"),
    "published": ("published", "audited"),
    "quarantined": ("quarantined",),
}
STAGE_STEPS = {"landed": 3, "audited": 2, "compacted": 1, "published": 0, "quarantined": 0}
EVENT_KINDS = ("operator_compact", "operator_publish", "unschedule")
MAX_PARTITIONS = 500
MAX_TICKS = 10_000

DEFAULT_PARTITIONS = (
    {"id": "2026-11-08", "stage": "landed", "priority": 8},
    {"id": "2026-11-07", "stage": "landed", "priority": 7},
    {"id": "2026-11-06", "stage": "audited", "priority": 6},
    {"id": "2026-11-05", "stage": "compacted", "priority": 5},
    {"id": "2026-11-04", "stage": "landed", "priority": 4},
    {"id": "2026-11-03", "stage": "quarantined", "priority": 3},
    {"id": "2026-11-02", "stage": "audited", "priority": 2},
    {"id": "2026-11-01", "stage": "published", "priority": 1},
    {"id": "2026-10-31", "stage": "landed", "priority": 0, "scheduled": False},
)
DEFAULT_EVENTS = (
    # The operator compacts the partition the job has just audited.
    {"tick": 2, "partition": "2026-11-08", "kind": "operator_compact"},
    # A manual publish lands for a pre-audited partition the job has not reached yet.
    {"tick": 4, "partition": "2026-11-06", "kind": "operator_publish"},
    # A downstream owner withdraws a partition from the backfill.
    {"tick": 6, "partition": "2026-11-04", "kind": "unschedule"},
)


@dataclass(frozen=True)
class Partition:
    id: str
    stage: str
    priority: int
    scheduled: bool


@dataclass(frozen=True)
class Scenario:
    partitions: tuple
    events: tuple
    max_ticks: int

    def initial_state(self):
        state = frozenset()
        for p in self.partitions:
            state |= facts(p.id, *STAGE_FACTS[p.stage])
            if p.scheduled:
                state |= facts(p.id, "scheduled")
        return state

    def desires(self):
        return tuple(Desire(p.id, p.id, facts(p.id, "scheduled"), facts(p.id, "published"),
                            p.priority) for p in self.partitions)

    def changes(self):
        merged = {}
        for tick, pid, kind in self.events:
            add, remove = merged.get(tick, (frozenset(), frozenset()))
            if kind == "operator_compact":
                # Operator compaction supersedes any earlier stage (including quarantine)
                # and carries operator sign-off (audited) so publish can run next.
                add |= facts(pid, "compacted", "audited")
                remove |= facts(pid, "landed", "quarantined")
            elif kind == "operator_publish":
                add |= facts(pid, "published", "audited")
                remove |= facts(pid, "landed", "compacted", "quarantined")
            else:
                remove |= facts(pid, "scheduled")
            merged[tick] = (add, remove)
        return {tick: Change(add, remove) for tick, (add, remove) in merged.items()}

    def make_world(self):
        """A fresh live world; strategies never share mutable simulator state."""
        return World(self.initial_state(), self.changes())


def build_scenario(partitions=DEFAULT_PARTITIONS, events=DEFAULT_EVENTS, max_ticks=None):
    rows = require_sequence(partitions, "partitions")
    if not rows:
        raise ValueError("partitions must not be empty")
    if len(rows) > MAX_PARTITIONS:
        raise ValueError(f"at most {MAX_PARTITIONS} partitions are supported")
    parsed = []
    for i, row in enumerate(rows):
        name = f"partitions[{i}]"
        require_record(row, name, ("id", "stage", "priority"), ("scheduled",))
        parsed.append(Partition(
            require_id(row["id"], f"{name}.id"),
            require_choice(row["stage"], f"{name}.stage", STAGES),
            require_int(row["priority"], f"{name}.priority", -1000, 1000),
            require_bool(row.get("scheduled", True), f"{name}.scheduled")))
    require_unique((p.id for p in parsed), "partition id")
    known = {p.id for p in parsed}

    if max_ticks is None:
        max_ticks = 4 * len(parsed) + 20
    max_ticks = require_int(max_ticks, "max_ticks", 1, MAX_TICKS)

    scripted = []
    for i, row in enumerate(require_sequence(events, "events")):
        name = f"events[{i}]"
        require_record(row, name, ("tick", "partition", "kind"))
        tick = require_int(row["tick"], f"{name}.tick", 1, MAX_TICKS)
        pid = require_id(row["partition"], f"{name}.partition")
        if pid not in known:
            raise ValueError(f"{name}.partition refers to unknown partition {pid!r}")
        scripted.append((tick, pid, require_choice(row["kind"], f"{name}.kind", EVENT_KINDS)))
    require_unique(((t, p) for t, p, _ in scripted), "event (tick, partition)")
    return Scenario(tuple(parsed), tuple(sorted(scripted)), max_ticks)


def stage_of(state, pid):
    """Current lifecycle stage for ``pid`` in ``state``."""
    if (pid, "published") in state:
        return "published"
    if (pid, "compacted") in state:
        return "compacted"
    if (pid, "landed") in state and (pid, "audited") in state:
        return "audited"
    if (pid, "landed") in state:
        return "landed"
    if (pid, "quarantined") in state:
        return "quarantined"
    return "none"


def _drain(world, tick):
    """Apply scripted events after a strategy stops so final states share one horizon."""
    for later in sorted(t for t in world.events if t > tick):
        world.observe(later)


def run_agent(scenario, shared, world=None, desires=None):
    """Run the BDI agent on a fresh world (or a prebuilt one from ``make_world``)."""
    world = scenario.make_world() if world is None else world
    desires = scenario.desires() if desires is None else desires
    report = Agent(world, desires, shared=shared,
                   operations=OPERATIONS).run(scenario.max_ticks)
    _drain(world, report["ticks"])
    return report, world.state


def run_frozen_replay(scenario, world=None, desires=None):
    """Precompute one plan per partition, then replay it without re-sensing."""
    world = scenario.make_world() if world is None else world
    desires = scenario.desires() if desires is None else desires
    initial = world.state
    metrics = Metrics()
    queue = []
    for d in sorted(desires, key=lambda d: (-d.priority, d.id)):
        if d.goals <= initial or not d.context <= initial:
            continue
        if not reachable(d, initial, OPERATIONS):
            continue
        plan = bfs(d, initial, OPERATIONS, metrics)
        if plan.verdict == "ok":
            queue.extend((d, i, action) for i, action in enumerate(plan.actions))
    executed = failed = wasted = 0
    dead = set()
    trace = []
    tick = 0
    for d, _, action in queue:
        if d.id in dead:
            continue
        if tick >= scenario.max_ticks:
            break
        tick += 1
        state = world.observe(tick)
        if world.execute(action):
            executed += 1
            if not d.context <= state:
                wasted += 1
            trace.append({"tick": tick, "event": "execute", "id": d.id, "detail": action.op.name})
        else:
            failed += 1
            dead.add(d.id)
            trace.append({"tick": tick, "event": "failed", "id": d.id, "detail": action.op.name})
    _drain(world, tick)
    return {"planner_calls": metrics.planner_calls, "simulated_steps": metrics.simulated_steps,
            "executed_actions": executed, "failed_actions": failed, "wasted_actions": wasted,
            "ticks": tick, "trace": trace}, world.state


def _summary(scenario, final, executed, failed, wasted, planner_calls, ticks, status,
             relinearizations=0, simulated_steps=0):
    scheduled = [p for p in scenario.partitions if (p.id, "scheduled") in final]
    published = [p for p in scheduled if (p.id, "published") in final]
    return {
        "status": status,
        "ticks": ticks,
        "planner_calls": planner_calls,
        "simulated_steps": simulated_steps,
        "executed_actions": executed,
        "failed_actions": failed,
        "wasted_actions": wasted,
        "relinearizations": relinearizations,
        "scheduled_at_end": len(scheduled),
        "scheduled_published": len(published),
        "scheduled_unpublished": sorted(p.id for p in scheduled if p not in published),
    }


def _agent_summary(scenario, report, final):
    m = report["metrics"]
    unscheduled_at = {}
    for t, pid, kind in scenario.events:
        if kind == "unschedule":
            unscheduled_at.setdefault(pid, t)
    wasted = 0
    for e in report["trace"]:
        if (e["event"] == "execute" and e["id"] in unscheduled_at
                and e["tick"] >= unscheduled_at[e["id"]]):
            wasted += 1
    return _summary(scenario, final, m["executed_actions"], m["execution_failures"], wasted,
                    m["planner_calls"], report["ticks"], report["status"],
                    m["relinearizations"], m["simulated_steps"])


def evaluate(scenario):
    shared_report, shared_final = run_agent(scenario, True)
    bfs_report, bfs_final = run_agent(scenario, False)
    frozen, frozen_final = run_frozen_replay(scenario)
    strategies = {
        "shared": _agent_summary(scenario, shared_report, shared_final),
        "per_record_bfs": _agent_summary(scenario, bfs_report, bfs_final),
        "frozen_replay": _summary(scenario, frozen_final, frozen["executed_actions"],
                                  frozen["failed_actions"], frozen["wasted_actions"],
                                  frozen["planner_calls"], frozen["ticks"], "replayed",
                                  simulated_steps=frozen["simulated_steps"]),
    }
    strategies["shared"]["sketch_candidates"] = shared_report["metrics"]["sketch_candidates"]
    strategies["shared"]["commit_rounds"] = _commit_rounds(shared_report["trace"])

    initial = scenario.initial_state()
    desire_by_id = {d.id: d for d in scenario.desires()}
    acted = {}
    for e in shared_report["trace"]:
        if e["event"] == "execute":
            acted.setdefault(e["id"], []).append(e["detail"])
    partitions = []
    for p in scenario.partitions:
        if not p.scheduled:
            outcome = "outside_window"
        elif (p.id, "scheduled") not in shared_final:
            outcome = "unscheduled_mid_run"
        elif (p.id, "published") in shared_final:
            if (p.id, "published") in initial:
                outcome = "already_published"
            elif "publish" in acted.get(p.id, []):
                outcome = "published_by_job"
            else:
                outcome = "published_externally"
        elif not reachable(desire_by_id[p.id], shared_final, OPERATIONS):
            outcome = "unreachable"
        else:
            outcome = "stranded"
        partitions.append({"id": p.id, "initial_stage": p.stage,
                           "final_stage": stage_of(shared_final, p.id),
                           "job_actions": list(acted.get(p.id, [])), "outcome": outcome})
    timeline = [dict(e) for e in shared_report["trace"]
                if e["event"] in {"commit", "execute", "refresh", "fulfilled", "retire",
                                  "unreachable"}]
    return strategies, partitions, timeline, shared_report["status"]


def _commit_rounds(trace):
    rounds, last = 0, None
    for e in trace:
        if e["event"] == "commit" and e["tick"] != last:
            rounds += 1
            last = e["tick"]
    return rounds


def run(partitions=DEFAULT_PARTITIONS, events=DEFAULT_EVENTS, *, max_ticks=None):
    """Run the backfill scenario under all three strategies and return plain data."""
    scenario = build_scenario(partitions, events, max_ticks)
    strategies, outcomes, timeline, status = evaluate(scenario)
    shared, frozen = strategies["shared"], strategies["frozen_replay"]
    counts = {}
    for row in outcomes:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    metrics = {
        "partitions": len(scenario.partitions),
        "scheduled_at_end": shared["scheduled_at_end"],
        "shared_published": shared["scheduled_published"],
        "bfs_published": strategies["per_record_bfs"]["scheduled_published"],
        "frozen_published": frozen["scheduled_published"],
        "shared_planner_calls": shared["planner_calls"],
        "bfs_planner_calls": strategies["per_record_bfs"]["planner_calls"],
        "shared_executed_actions": shared["executed_actions"],
        "frozen_failed_actions": frozen["failed_actions"],
        "frozen_wasted_actions": frozen["wasted_actions"],
        "shared_relinearizations": shared["relinearizations"],
        "outcomes": dict(sorted(counts.items())),
    }
    return {"slug": SLUG, "title": TITLE, "summary": SUMMARY, "metrics": metrics,
            "result": {"status": status, "strategies": strategies, "partitions": outcomes,
                       "timeline": timeline}}


def generate_backlog(count, seed):
    """A seeded backlog of ``count`` daily partitions and active-window operator events.

    Operator events target scheduled, in-flight partitions (never quarantined or
    already-published ones). A share of ``operator_compact`` events is scheduled
    right after a ``landed`` partition begins executing so multi-scale workloads
    genuinely exercise mid-intention relinearization alongside lazy first-bind
    skipping and mid-run withdrawals.
    """
    count = require_int(count, "count", 1, MAX_PARTITIONS)
    seed = require_int(seed, "seed", 0, 2**32 - 1)
    rng = random.Random(seed)
    newest = date(2026, 11, 30)
    partitions = []
    for i in range(count):
        stage = rng.choices(STAGES, weights=(45, 22, 13, 12, 8))[0]
        partitions.append({"id": (newest - timedelta(days=i)).isoformat(), "stage": stage,
                           "priority": count - i, "scheduled": rng.random() >= 0.05})

    active = [p for p in sorted(partitions, key=lambda r: (-r["priority"], r["id"]))
              if p["scheduled"] and STAGE_STEPS[p["stage"]] > 0]
    if not active:
        return partitions, []

    target_events = min(len(active), max(1, count // 4))
    landed = [p for p in active if p["stage"] == "landed"]
    mid_hits = set()
    if landed:
        mid_count = min(len(landed), max(1, target_events // 3))
        mid_hits = {p["id"] for p in rng.sample(landed, mid_count)}

    others = [p for p in active if p["id"] not in mid_hits]
    extra_count = min(len(others), max(0, target_events - len(mid_hits)))
    extra_kinds = {}
    for p in rng.sample(others, extra_count):
        kinds = ("operator_publish", "unschedule") if p["stage"] == "compacted" else EVENT_KINDS
        extra_kinds[p["id"]] = rng.choice(kinds)

    # Walk active partitions in priority order, tracking the expected backfill clock
    # so operator events land during the active run rather than after completion.
    events, used_pairs = [], set()
    clock = 1
    for p in active:
        pid = p["id"]
        steps = STAGE_STEPS[p["stage"]]
        if pid in mid_hits:
            # Arrive right after the first step (audit) so the cached suffix goes stale.
            tick = clock + 1
            if (tick, pid) not in used_pairs:
                used_pairs.add((tick, pid))
                events.append({"tick": tick, "partition": pid, "kind": "operator_compact"})
                clock += 2
                continue
        elif pid in extra_kinds:
            kind = extra_kinds[pid]
            tick = rng.randint(1, clock)
            if (tick, pid) not in used_pairs:
                used_pairs.add((tick, pid))
                events.append({"tick": tick, "partition": pid, "kind": kind})
                if kind == "operator_compact":
                    clock += 1
                continue
        clock += steps

    events.sort(key=lambda e: (e["tick"], e["partition"]))
    return partitions, events
