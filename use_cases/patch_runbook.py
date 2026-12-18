"""Fleet patch runbook that routes around a broken tool path on one host.

During a maintenance window every alerting host must be drained, patched and
restored to service. One host cannot reach the package mirror, so its ``patch``
step fails every time. The fleet also has a fallback ``reimage`` operation that
reaches the same ``patched`` stage from ``drained``. A quarantined host has no
operation that can recover it, and one host is outside the window.

The repository's shared planner remembers each failed (belief snapshot, action
suffix) pair, retires the stuck intention so lower-priority hosts keep moving,
and on a later commitment round skips the failing sketch to pick the ``reimage``
fallback (primary-vs-fallback order relies on lexical operation order,
``"patch" < "reimage"``). The repository's built-in ``per_host_bfs`` baseline
does not take a failed-attempt exclusion set, so it always returns the same
shortest path and strands the broken host once that path is in its failure
memory.

Shared synthesis carries concrete trade-offs that this module reports rather
than hides: because failure memory is keyed on the full belief snapshot, healthy
hosts progressing can reset the snapshot and let broken hosts fail more than
twice in larger fleets; a shared fallback program reroutes every host in its
commitment group, reimaging healthy hosts tracked under
``reimaged_without_broken_patch``; and with ``fallback=False`` on large fleets
where six or more unrecoverable hosts accumulate, ``synthesize()`` can exhaust
its 10,000-sketch budget and halt before reaching remaining healthy hosts.
"""
from dataclasses import dataclass
import random

from intentions.agent import Agent
from intentions.domain import Desire, World, facts, transition

from ._validation import (require_bool, require_choice, require_id, require_int,
                          require_record, require_sequence, require_unique)

SLUG = "patch_runbook"
TITLE = "Fleet patch runbook with failure memory and a fallback route"
SUMMARY = ("Drain, patch and restore a server fleet inside a maintenance window when one host's "
           "patch tool is broken, using failure memory to reroute that host through a reimage "
           "fallback without starving the rest of the fleet.")

DRAIN = transition("drain", "alerting", "drained")
PATCH = transition("patch", "drained", "patched")
REIMAGE = transition("reimage", "drained", "patched")
RESTORE = transition("restore", "patched", "restored")
ALL_OPERATIONS = (DRAIN, PATCH, REIMAGE, RESTORE)
OPERATION_NAMES = tuple(op.name for op in ALL_OPERATIONS)
STATES = ("alerting", "drained", "patched", "restored", "quarantined")
MAX_HOSTS = 300
MAX_TICKS = 10_000

DEFAULT_HOSTS = (
    {"id": "web-01", "state": "alerting", "priority": 9},
    {"id": "web-02", "state": "alerting", "priority": 8},
    {"id": "web-03", "state": "alerting", "priority": 7},
    {"id": "db-01", "state": "drained", "priority": 6},
    {"id": "cache-01", "state": "patched", "priority": 5},
    {"id": "edge-01", "state": "quarantined", "priority": 4},
    {"id": "batch-01", "state": "alerting", "priority": 3, "in_window": False},
)
# web-03 sits in a subnet that cannot reach the package mirror.
DEFAULT_BLOCKED = ({"host": "web-03", "operation": "patch"},)


@dataclass(frozen=True)
class Host:
    id: str
    state: str
    priority: int
    in_window: bool


@dataclass(frozen=True)
class Scenario:
    hosts: tuple
    blocked: tuple
    operations: tuple
    max_ticks: int

    def initial_state(self):
        state = frozenset()
        for h in self.hosts:
            state |= facts(h.id, h.state)
            if h.in_window:
                state |= facts(h.id, "in_window")
        return state

    def desires(self):
        return tuple(Desire(h.id, h.id, facts(h.id, "in_window"), facts(h.id, "restored"),
                            h.priority) for h in self.hosts)

    def make_world(self):
        by_name = {op.name: op for op in ALL_OPERATIONS}
        return World(self.initial_state(),
                     blocked={by_name[op].bind(host) for host, op in self.blocked})


def build_scenario(hosts=DEFAULT_HOSTS, blocked=DEFAULT_BLOCKED, *, fallback=True,
                   max_ticks=None):
    rows = require_sequence(hosts, "hosts")
    if not rows:
        raise ValueError("hosts must not be empty")
    if len(rows) > MAX_HOSTS:
        raise ValueError(f"at most {MAX_HOSTS} hosts are supported")
    parsed = []
    for i, row in enumerate(rows):
        name = f"hosts[{i}]"
        require_record(row, name, ("id", "state", "priority"), ("in_window",))
        parsed.append(Host(require_id(row["id"], f"{name}.id"),
                           require_choice(row["state"], f"{name}.state", STATES),
                           require_int(row["priority"], f"{name}.priority", -1000, 1000),
                           require_bool(row.get("in_window", True), f"{name}.in_window")))
    require_unique((h.id for h in parsed), "host id")
    known = {h.id for h in parsed}
    fallback = require_bool(fallback, "fallback")
    operations = ALL_OPERATIONS if fallback else (DRAIN, PATCH, RESTORE)

    pairs = []
    for i, row in enumerate(require_sequence(blocked, "blocked")):
        name = f"blocked[{i}]"
        require_record(row, name, ("host", "operation"))
        host = require_id(row["host"], f"{name}.host")
        if host not in known:
            raise ValueError(f"{name}.host refers to unknown host {host!r}")
        pairs.append((host, require_choice(row["operation"], f"{name}.operation",
                                           OPERATION_NAMES)))
    require_unique(pairs, "blocked (host, operation)")

    if max_ticks is None:
        max_ticks = 6 * len(parsed) + 20
    max_ticks = require_int(max_ticks, "max_ticks", 1, MAX_TICKS)
    return Scenario(tuple(parsed), tuple(sorted(pairs)), operations, max_ticks)


def run_agent(scenario, shared, world=None, desires=None):
    """Run the BDI agent on a fresh world (or a prebuilt one from ``make_world``)."""
    world = scenario.make_world() if world is None else world
    desires = scenario.desires() if desires is None else desires
    report = Agent(world, desires, shared=shared,
                   operations=scenario.operations).run(scenario.max_ticks)
    return report, world.state


def summarize(scenario, report, final):
    m = report["metrics"]
    trace = report["trace"]
    in_window = [h for h in scenario.hosts if h.in_window]
    restored = sorted(h.id for h in in_window if (h.id, "restored") in final)
    unreachable = sorted({e["id"] for e in trace if e["event"] == "unreachable"})
    rerouted = sorted({e["id"] for e in trace
                       if e["event"] == "execute" and e["detail"] == "reimage"})
    broken = {host for host, op in scenario.blocked if op == "patch"}
    stranded = sorted(h.id for h in in_window
                      if h.id not in restored and h.id not in unreachable)
    return {
        "status": report["status"],
        "ticks": report["ticks"],
        "in_window_hosts": len(in_window),
        "restored": len(restored),
        "restored_hosts": restored,
        "unreachable_hosts": unreachable,
        "stranded_hosts": stranded,
        "rerouted_hosts": rerouted,
        # A shared program reroutes its whole group, not only the broken host.
        "reimaged_without_broken_patch": sorted(h for h in rerouted if h not in broken),
        "planner_calls": m["planner_calls"],
        "sketch_candidates": m["sketch_candidates"],
        "simulated_steps": m["simulated_steps"],
        "executed_actions": m["executed_actions"],
        "execution_failures": m["execution_failures"],
        "abandoned_intentions": m["abandoned_intentions"],
        "relinearizations": m["relinearizations"],
        "max_idle_gap_ticks": _max_idle_gap(trace, report["ticks"]),
    }


def _max_idle_gap(trace, ticks):
    """Longest run of ticks without a successful action up through the last active tick.

    Active ticks are those with an ``execute``, ``failed``, ``refresh`` or ``retire``
    event, so trailing failure/retry stalls are counted while a final idle-check tick
    after all actionable work finishes is not.
    """
    busy = sorted({e["tick"] for e in trace if e["event"] == "execute"})
    if not busy:
        return ticks
    gaps, previous = [busy[0] - 1], busy[0]
    for t in busy[1:]:
        gaps.append(t - previous - 1)
        previous = t
    active_end = max([busy[-1]] + [e["tick"] for e in trace
                                   if e["event"] in {"failed", "refresh", "retire"}])
    gaps.append(active_end - busy[-1])
    return max(gaps)


def run(hosts=DEFAULT_HOSTS, blocked=DEFAULT_BLOCKED, *, fallback=True, max_ticks=None):
    """Run the runbook with the shared planner and with per-host BFS."""
    scenario = build_scenario(hosts, blocked, fallback=fallback, max_ticks=max_ticks)
    shared_report, shared_final = run_agent(scenario, True)
    bfs_report, bfs_final = run_agent(scenario, False)
    shared = summarize(scenario, shared_report, shared_final)
    baseline = summarize(scenario, bfs_report, bfs_final)
    actions = {}
    for e in shared_report["trace"]:
        if e["event"] in {"execute", "failed"}:
            actions.setdefault(e["id"], []).append(
                e["detail"] if e["event"] == "execute" else f"{e['detail']}!failed")
    hosts_out = [{"id": h.id, "initial_state": h.state, "in_window": h.in_window,
                  "shared_actions": list(actions.get(h.id, [])),
                  "restored_shared": h.id in shared["restored_hosts"],
                  "restored_bfs": h.id in baseline["restored_hosts"]}
                 for h in scenario.hosts]
    metrics = {
        "in_window_hosts": shared["in_window_hosts"],
        "shared_restored": shared["restored"],
        "bfs_restored": baseline["restored"],
        "shared_rerouted": len(shared["rerouted_hosts"]),
        "shared_reimaged_without_broken_patch": len(shared["reimaged_without_broken_patch"]),
        "shared_execution_failures": shared["execution_failures"],
        "bfs_execution_failures": baseline["execution_failures"],
        "shared_stranded": len(shared["stranded_hosts"]),
        "bfs_stranded": len(baseline["stranded_hosts"]),
        "unreachable": len(shared["unreachable_hosts"]),
        "shared_planner_calls": shared["planner_calls"],
        "bfs_planner_calls": baseline["planner_calls"],
    }
    timeline = [dict(e) for e in shared_report["trace"]
                if e["event"] in {"commit", "execute", "failed", "refresh", "retire",
                                  "fulfilled"}]
    return {"slug": SLUG, "title": TITLE, "summary": SUMMARY, "metrics": metrics,
            "result": {"fallback": scenario.operations == ALL_OPERATIONS,
                       "strategies": {"shared": shared, "per_host_bfs": baseline},
                       "hosts": hosts_out, "timeline": timeline}}


def generate_fleet(count, seed, broken_fraction=0.1):
    """A seeded fleet of ``count`` hosts with broken patch paths on in-window hosts."""
    count = require_int(count, "count", 1, MAX_HOSTS)
    seed = require_int(seed, "seed", 0, 2**32 - 1)
    if isinstance(broken_fraction, bool) or not isinstance(broken_fraction, (int, float)):
        raise TypeError("broken_fraction must be a number")
    if not 0.0 <= broken_fraction <= 1.0:  # also rejects NaN
        raise ValueError("broken_fraction must be between 0 and 1")
    rng = random.Random(seed)
    roles = ("web", "api", "db", "cache", "queue")
    hosts, blocked = [], []
    for i in range(count):
        state = rng.choices(STATES, weights=(60, 15, 10, 8, 7))[0]
        host = f"{roles[i % len(roles)]}-{i:03d}"
        in_window = rng.random() >= 0.05
        hosts.append({"id": host, "state": state, "priority": count - i,
                      "in_window": in_window})
        if in_window and state in {"alerting", "drained"} and rng.random() < broken_fraction:
            blocked.append({"host": host, "operation": "patch"})
    return hosts, blocked
