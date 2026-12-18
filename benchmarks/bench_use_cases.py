"""Offline wall-clock, memory and outcome benchmarks for the practical scenarios.

Each scenario is measured at several seeded workload sizes. The repository's
shared planner and its baselines run on identical, prebuilt worlds: fixture
construction and input validation happen before the timed loop, every timed
call receives its own fresh world, and peak memory is measured in a separate
``tracemalloc`` pass so tracing overhead never inflates the latency numbers.

    python -m benchmarks.bench_use_cases            # table
    python -m benchmarks.bench_use_cases --json     # machine-readable
    python -m benchmarks.bench_use_cases --runs 30 --seed 7
"""
import argparse
import gc
from itertools import combinations, islice
import json
import math
import platform
import sys
import time
import tracemalloc

from intentions.domain import Desire, facts
from intentions.planner import subsets
from use_cases import partition_backfill, patch_runbook

BACKFILL_SCALES = (12, 36, 120)
FLEET_SCALES = (12, 48, 120)
PRIMARY_BACKFILL = 36
PRIMARY_FLEET = 48
SUBSET_RECORDS = 24
SUBSET_GROUPS = 20
FULL_SORT_MAX_RUNS = 5


def percentile(samples, q):
    """Linearly interpolated percentile (R-7) of a non-empty sample."""
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def measure(fn, inputs):
    """Time ``fn`` once per prepared input; the first input is an untimed warm-up."""
    fn(inputs[0])
    samples = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for item in inputs[1:]:
            start = time.perf_counter()
            fn(item)
            samples.append((time.perf_counter() - start) * 1000.0)
    finally:
        if gc_was_enabled:
            gc.enable()
    mean = sum(samples) / len(samples)
    return {
        "runs": len(samples),
        "mean_ms": round(mean, 4),
        "p50_ms": round(percentile(samples, 50), 4),
        "p95_ms": round(percentile(samples, 95), 4),
        "ops_per_sec": round(1000.0 / mean, 2) if mean > 0 else None,
    }


def peak_memory_kb(fn, item):
    """Peak traced allocation for one call, in an isolated tracemalloc session."""
    if tracemalloc.is_tracing():
        tracemalloc.stop()
    gc.collect()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        fn(item)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return round(peak / 1024.0, 2)


def timed(fn, make_input, runs):
    inputs = [make_input() for _ in range(runs + 1)]  # setup excluded from timing
    stats = measure(fn, inputs)
    stats["peak_memory_kb"] = peak_memory_kb(fn, make_input())
    return stats


def bench_backfill(runs, seed):
    mod = partition_backfill
    scales = []
    for size in BACKFILL_SCALES:
        partitions, events = mod.generate_backlog(size, seed + size)
        scenario = mod.build_scenario(partitions, events)
        desires = scenario.desires()
        strategies, _, _, _ = mod.evaluate(scenario)
        shared, bfs_row, frozen = (strategies[k] for k in
                                   ("shared", "per_record_bfs", "frozen_replay"))
        # Sanity checks: both re-sensing agents act only on valid preconditions and reach
        # the same published set; a frozen plan can never publish more.
        if shared["failed_actions"] or bfs_row["failed_actions"]:
            raise RuntimeError(f"agent execution failed at scale {size}")
        if shared["scheduled_unpublished"] != bfs_row["scheduled_unpublished"]:
            raise RuntimeError(f"shared and BFS agents disagree at scale {size}")
        if frozen["scheduled_published"] > shared["scheduled_published"]:
            raise RuntimeError(f"frozen replay outperformed re-sensing at scale {size}")
        make = scenario.make_world
        scales.append({
            "partitions": size,
            "events": len(scenario.events),
            "shared": timed(lambda w: mod.run_agent(scenario, True, w, desires), make, runs),
            "per_record_bfs": timed(lambda w: mod.run_agent(scenario, False, w, desires),
                                    make, runs),
            "frozen_replay": timed(lambda w: mod.run_frozen_replay(scenario, w, desires),
                                   make, runs),
            "quality": {
                "scheduled_at_end": shared["scheduled_at_end"],
                "published": {"shared": shared["scheduled_published"],
                              "per_record_bfs": bfs_row["scheduled_published"],
                              "frozen_replay": frozen["scheduled_published"]},
                "planner_calls": {"shared": shared["planner_calls"],
                                  "per_record_bfs": bfs_row["planner_calls"],
                                  "frozen_replay": frozen["planner_calls"]},
                "executed_actions": {"shared": shared["executed_actions"],
                                     "per_record_bfs": bfs_row["executed_actions"],
                                     "frozen_replay": frozen["executed_actions"]},
                "frozen_failed_actions": frozen["failed_actions"],
                "frozen_wasted_actions": frozen["wasted_actions"],
                "shared_sketch_candidates": shared["sketch_candidates"],
                "shared_commit_rounds": shared["commit_rounds"],
                "shared_relinearizations": shared["relinearizations"],
            },
        })
    return _entry(mod, scales, "partitions", PRIMARY_BACKFILL, "per_record_bfs",
                  subset_ordering=bench_subset_ordering(runs, seed))


def bench_runbook(runs, seed):
    mod = patch_runbook
    scales = []
    for size in FLEET_SCALES:
        hosts, blocked = mod.generate_fleet(size, seed + size)
        scenario = mod.build_scenario(hosts, blocked)
        desires = scenario.desires()
        rows = {}
        for name, shared in (("shared", True), ("per_host_bfs", False)):
            report, final = mod.run_agent(scenario, shared)
            rows[name] = mod.summarize(scenario, report, final)
        shared_row, bfs_row = rows["shared"], rows["per_host_bfs"]
        if shared_row["unreachable_hosts"] != bfs_row["unreachable_hosts"]:
            raise RuntimeError(f"reachability filters disagree at scale {size}")
        for row in rows.values():
            if row["restored"] + len(row["unreachable_hosts"]) + len(row["stranded_hosts"]) \
                    != row["in_window_hosts"]:
                raise RuntimeError(f"host accounting mismatch at scale {size}")
        make = scenario.make_world
        scales.append({
            "hosts": size,
            "broken_patch_paths": len(blocked),
            "shared": timed(lambda w: mod.run_agent(scenario, True, w, desires), make, runs),
            "per_host_bfs": timed(lambda w: mod.run_agent(scenario, False, w, desires),
                                  make, runs),
            "quality": {
                "in_window_hosts": shared_row["in_window_hosts"],
                "restored": {"shared": shared_row["restored"],
                             "per_host_bfs": bfs_row["restored"]},
                "stranded": {"shared": len(shared_row["stranded_hosts"]),
                             "per_host_bfs": len(bfs_row["stranded_hosts"])},
                "execution_failures": {"shared": shared_row["execution_failures"],
                                       "per_host_bfs": bfs_row["execution_failures"]},
                "executed_actions": {"shared": shared_row["executed_actions"],
                                     "per_host_bfs": bfs_row["executed_actions"]},
                "planner_calls": {"shared": shared_row["planner_calls"],
                                  "per_host_bfs": bfs_row["planner_calls"]},
                "unreachable": len(shared_row["unreachable_hosts"]),
                "shared_rerouted": len(shared_row["rerouted_hosts"]),
                "shared_reimaged_without_broken_patch":
                    len(shared_row["reimaged_without_broken_patch"]),
                "ticks": {"shared": shared_row["ticks"], "per_host_bfs": bfs_row["ticks"]},
            },
        })
    return _entry(mod, scales, "hosts", PRIMARY_FLEET, "per_host_bfs")


def _legacy_subsets(desires):
    """The previous implementation: materialize and sort every combination."""
    ordered = sorted(desires, key=lambda d: d.id)
    for size in range(min(len(ordered), 6), 0, -1):
        yield from sorted(combinations(ordered, size),
                          key=lambda group: (-sum(d.priority for d in group),
                                             tuple(d.id for d in group)))


def bench_subset_ordering(runs, seed):
    """First groups offered to the synthesizer: lazy best-first walk vs. full sort."""
    desires = [Desire(f"r{i:03d}", f"r{i:03d}", facts(f"r{i:03d}", "requested"),
                      facts(f"r{i:03d}", "done"), (i * 7 + seed) % 5)
               for i in range(SUBSET_RECORDS)]
    lazy = [tuple(d.id for d in g) for g in islice(subsets(desires), SUBSET_GROUPS)]
    eager = [tuple(d.id for d in g) for g in islice(_legacy_subsets(desires), SUBSET_GROUPS)]
    if lazy != eager:
        raise RuntimeError("lazy subset order diverged from the full sort")
    take = lambda gen: list(islice(gen, SUBSET_GROUPS))  # noqa: E731
    full_sort_runs = min(runs, FULL_SORT_MAX_RUNS)
    lazy_stats = timed(lambda d: take(subsets(d)), lambda: list(desires), runs)
    eager_stats = timed(lambda d: take(_legacy_subsets(d)), lambda: list(desires), full_sort_runs)
    speedup = (round(eager_stats["mean_ms"] / lazy_stats["mean_ms"], 1)
               if lazy_stats["mean_ms"] > 0 else None)
    return {"records": SUBSET_RECORDS, "groups": SUBSET_GROUPS, "identical_order": True,
            "requested_runs": runs, "full_sort_runs_capped_at": FULL_SORT_MAX_RUNS,
            "lazy": lazy_stats, "full_sort": eager_stats, "speedup": speedup}


def _entry(mod, scales, size_key, primary, baseline_key, **extra):
    main = next(s for s in scales if s[size_key] == primary)
    entry = {"slug": mod.SLUG, "title": mod.TITLE, "workload": f"{primary} {size_key}",
             "solution": "shared", "baseline": baseline_key}
    entry.update({k: main["shared"][k] for k in
                  ("runs", "mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb")})
    entry["baseline_mean_ms"] = main[baseline_key]["mean_ms"]
    entry["quality_metrics"] = main["quality"]
    entry["scales"] = scales
    entry.update(extra)
    return entry


def run_benchmarks(runs=20, seed=2026):
    if isinstance(runs, bool) or not isinstance(runs, int) or not 1 <= runs <= 1000:
        raise ValueError("runs must be an int between 1 and 1000")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**31:
        raise ValueError("seed must be an int between 0 and 2**31")
    return {"benchmarks": [bench_backfill(runs, seed), bench_runbook(runs, seed)],
            "config": {"runs": runs, "seed": seed,
                       "subset_full_sort_max_runs": FULL_SORT_MAX_RUNS,
                       "python": platform.python_version(),
                       "platform": platform.system(), "timer": "time.perf_counter",
                       "memory": "tracemalloc peak, separate pass"}}


def _positive_int(text):
    value = int(text)
    if not 1 <= value <= 1000:
        raise argparse.ArgumentTypeError("must be between 1 and 1000")
    return value


def _seed(text):
    value = int(text)
    if not 0 <= value <= 2**31:
        raise argparse.ArgumentTypeError("must be between 0 and 2**31")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.bench_use_cases",
                                     description="Benchmark the practical scenarios offline.")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument("--runs", type=_positive_int, default=20, help="timed runs per case")
    parser.add_argument("--seed", type=_seed, default=2026, help="workload generator seed")
    args = parser.parse_args(argv)
    report = run_benchmarks(args.runs, args.seed)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
        return 0
    for entry in report["benchmarks"]:
        print(f"{entry['slug']}  (solution=shared, baseline={entry['baseline']})")
        for scale in entry["scales"]:
            size = scale.get("partitions", scale.get("hosts"))
            cells = [f"{name} {scale[name]['mean_ms']:.2f} ms"
                     for name in scale if isinstance(scale[name], dict) and "mean_ms" in scale[name]]
            print(f"  n={size:<4} " + " | ".join(cells))
        if "subset_ordering" in entry:
            s = entry["subset_ordering"]
            print(f"  first {s['groups']} groups of {s['records']} records: lazy "
                  f"{s['lazy']['mean_ms']:.3f} ms vs full sort {s['full_sort']['mean_ms']:.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
