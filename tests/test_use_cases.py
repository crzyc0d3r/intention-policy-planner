"""End-to-end, validation, isolation and benchmark-harness tests for ``use_cases``."""
import copy
from collections import Counter
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest

from benchmarks import bench_use_cases as bench
from intentions.agent import Agent
from intentions.domain import Desire, facts
from intentions.planner import Metrics, bfs, reachable, subsets, synthesize
from intentions.program import linearize
from use_cases import USE_CASES, run_all
from use_cases import partition_backfill as pb
from use_cases import patch_runbook as pr

ROOT = Path(__file__).resolve().parents[1]


def run_module(*args, hash_seed="0"):
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_API_KEY", "_TOKEN"))}
    env.update(PYTHONHASHSEED=hash_seed, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    return subprocess.run([sys.executable, "-B", "-m", *args], cwd=ROOT, env=env,
                          capture_output=True, timeout=120)


def legacy_subsets(desires):
    """Reference order: a full stable sort of every combination."""
    ordered = sorted(desires, key=lambda d: d.id)
    for size in range(min(len(ordered), 6), 0, -1):
        yield from sorted(combinations(ordered, size),
                          key=lambda g: (-sum(d.priority for d in g), tuple(d.id for d in g)))


def assert_outcome_accounting(test, output):
    """Exact reconciliation between per-partition outcomes and aggregate metrics."""
    m = output["metrics"]
    shared = output["result"]["strategies"]["shared"]
    oc = m["outcomes"]
    published_sum = (oc.get("already_published", 0) + oc.get("published_by_job", 0)
                     + oc.get("published_externally", 0))
    unpublished_sum = oc.get("unreachable", 0) + oc.get("stranded", 0)
    total_sum = (oc.get("outside_window", 0) + oc.get("unscheduled_mid_run", 0)
                 + m["scheduled_at_end"])
    test.assertEqual(published_sum, m["shared_published"])
    test.assertEqual(unpublished_sum, len(shared["scheduled_unpublished"]))
    test.assertEqual(total_sum, m["partitions"])
    for row in output["result"]["partitions"]:
        if row["final_stage"] == "published":
            test.assertNotEqual(row["outcome"], "unreachable")


class PartitionBackfillTests(unittest.TestCase):
    def setUp(self):
        self.result = pb.run()
        self.strategies = self.result["result"]["strategies"]

    def test_default_metrics_are_exact(self):
        self.assertEqual(self.result["slug"], "partition_backfill")
        self.assertEqual(self.result["metrics"], {
            "partitions": 9, "scheduled_at_end": 7, "shared_published": 6,
            "bfs_published": 6, "frozen_published": 5, "shared_planner_calls": 1,
            "bfs_planner_calls": 7, "shared_executed_actions": 8,
            "frozen_failed_actions": 2, "frozen_wasted_actions": 3,
            "shared_relinearizations": 1,
            "outcomes": {"already_published": 1, "outside_window": 1, "published_by_job": 4,
                         "published_externally": 1, "unreachable": 1,
                         "unscheduled_mid_run": 1}})
        assert_outcome_accounting(self, self.result)

    def test_shared_timeline_late_binds_and_skips_external_work(self):
        steps = [(e["tick"], e["event"], e["id"], e["detail"])
                 for e in self.result["result"]["timeline"]
                 if e["event"] in {"execute", "refresh", "retire"}]
        self.assertEqual(steps, [
            (1, "execute", "2026-11-08", "audit"),
            (2, "refresh", "2026-11-08", ""),
            (2, "execute", "2026-11-08", "publish"),
            (3, "execute", "2026-11-07", "audit"),
            (4, "execute", "2026-11-07", "compact"),
            (5, "execute", "2026-11-07", "publish"),
            (6, "retire", "2026-11-04", "context_lost"),
            (6, "execute", "2026-11-05", "publish"),
            (7, "execute", "2026-11-02", "compact"),
            (8, "execute", "2026-11-02", "publish")])
        by_id = {row["id"]: row for row in self.result["result"]["partitions"]}
        self.assertEqual(by_id["2026-11-08"]["job_actions"], ["audit", "publish"])
        self.assertEqual(by_id["2026-11-06"]["job_actions"], [])
        self.assertEqual(by_id["2026-11-06"]["outcome"], "published_externally")
        self.assertEqual(by_id["2026-11-04"]["final_stage"], "landed")

    def test_non_destructive_audit_relies_on_guard_to_skip(self):
        """A pre-audited partition still satisfies audit's precondition, so Guard skips it."""
        scenario = pb.build_scenario()
        state = scenario.initial_state()
        desire = next(d for d in scenario.desires() if d.id == "2026-11-02")
        self.assertTrue(pb.AUDIT.bind("2026-11-02").applicable(state))
        solution = synthesize([desire], state, pb.OPERATIONS, Metrics())
        self.assertEqual(solution.verdict, "ok")
        path = linearize(solution.program, desire, state)
        self.assertEqual(path.verdict, "ok")
        self.assertEqual([a.op.name for a in path.actions], ["compact", "publish"])

    def test_commitment_filters_context_goal_and_reachability(self):
        commits = [e["id"] for e in self.result["result"]["timeline"] if e["event"] == "commit"]
        self.assertEqual(commits, ["2026-11-02", "2026-11-04", "2026-11-05", "2026-11-06",
                                   "2026-11-07", "2026-11-08"])
        unreachable = {e["id"] for e in self.result["result"]["timeline"]
                       if e["event"] == "unreachable"}
        self.assertEqual(unreachable, {"2026-11-03"})
        self.assertEqual(self.strategies["shared"]["commit_rounds"], 1)
        self.assertEqual(self.strategies["shared"]["sketch_candidates"], 19)

    def test_frozen_replay_fails_on_stale_plans_and_wastes_work(self):
        frozen = self.strategies["frozen_replay"]
        self.assertEqual((frozen["executed_actions"], frozen["failed_actions"],
                          frozen["wasted_actions"], frozen["planner_calls"]), (10, 2, 3, 6))
        self.assertEqual(frozen["scheduled_unpublished"], ["2026-11-03", "2026-11-08"])
        shared, bfs_row = self.strategies["shared"], self.strategies["per_record_bfs"]
        self.assertEqual(shared["scheduled_unpublished"], ["2026-11-03"])
        self.assertEqual(bfs_row["scheduled_unpublished"], ["2026-11-03"])
        self.assertEqual((shared["failed_actions"], shared["wasted_actions"]), (0, 0))
        self.assertEqual((bfs_row["failed_actions"], bfs_row["wasted_actions"]), (0, 0))
        self.assertEqual((shared["planner_calls"], bfs_row["planner_calls"]), (1, 7))
        self.assertEqual((shared["simulated_steps"], bfs_row["simulated_steps"]), (144, 20))

    def test_frozen_replay_without_events_matches_agents(self):
        out = pb.run(events=[])
        m = out["metrics"]
        self.assertEqual((m["shared_published"], m["bfs_published"], m["frozen_published"]),
                         (7, 7, 7))
        self.assertEqual((m["frozen_failed_actions"], m["frozen_wasted_actions"]), (0, 0))
        self.assertEqual(m["shared_relinearizations"], 0)
        # Three landed (3 steps), two audited (2 steps) and one compacted (1 step).
        self.assertEqual(m["shared_executed_actions"], 14)

    def test_shared_program_oracle_matches_stage_distance(self):
        scenario = pb.build_scenario()
        state = scenario.initial_state()
        desires = {d.id: d for d in scenario.desires()}
        eligible = [d for d in desires.values() if d.context <= state and not d.goals <= state
                    and reachable(d, state, pb.OPERATIONS)]
        solution = synthesize(eligible, state, pb.OPERATIONS, Metrics())
        self.assertEqual(solution.verdict, "ok")
        self.assertEqual(len(solution.desires), 6)
        expected = {"landed": 3, "audited": 2, "compacted": 1}
        for p in scenario.partitions:
            if p.id in {d.id for d in solution.desires}:
                path = linearize(solution.program, desires[p.id], state)
                ref = bfs(desires[p.id], state, pb.OPERATIONS, Metrics())
                self.assertEqual(path.verdict, "ok")
                self.assertEqual(len(path.actions), expected[p.stage])
                self.assertEqual(path.actions, ref.actions)

    def test_generated_backlog_respects_six_goal_commitments_and_relinearizes(self):
        partitions, events = pb.generate_backlog(36, 2062)
        self.assertEqual(len(events), 9)
        scenario = pb.build_scenario(partitions, events)
        report, _ = pb.run_agent(scenario, True)
        rounds = Counter(e["tick"] for e in report["trace"] if e["event"] == "commit")
        self.assertEqual(sorted(rounds.items()), [(1, 6), (10, 6), (24, 6), (36, 1)])
        out = pb.run(partitions, events)
        m = out["metrics"]
        self.assertEqual((m["shared_planner_calls"], m["bfs_planner_calls"]), (4, 25))
        self.assertEqual((m["shared_published"], m["bfs_published"], m["frozen_published"]),
                         (28, 28, 23))
        self.assertEqual((m["frozen_failed_actions"], m["frozen_wasted_actions"]), (8, 3))
        self.assertEqual(m["shared_relinearizations"], 3)
        assert_outcome_accounting(self, out)

    def test_quarantined_recovery_and_unscheduled_published_reconcile(self):
        """Regression tests for outcome classification and contradictory-fact removal."""
        # Quarantined p1 compacted by operator at tick 2 -> job publishes p1 cleanly.
        partitions = [
            {"id": "p2", "stage": "landed", "priority": 2},
            {"id": "p1", "stage": "quarantined", "priority": 1},
        ]
        events = [{"tick": 2, "partition": "p1", "kind": "operator_compact"}]
        scenario = pb.build_scenario(partitions, events)
        _, final_state = pb.run_agent(scenario, True)
        self.assertNotIn(("p1", "quarantined"), final_state)
        self.assertIn(("p1", "published"), final_state)
        out = pb.run(partitions, events)
        by_id = {r["id"]: r for r in out["result"]["partitions"]}
        self.assertEqual(by_id["p1"]["final_stage"], "published")
        self.assertEqual(by_id["p1"]["job_actions"], ["publish"])
        self.assertEqual(by_id["p1"]["outcome"], "published_by_job")
        self.assertEqual(out["metrics"]["shared_published"], 2)
        assert_outcome_accounting(self, out)

        # Initially-published partition unscheduled mid-run matches scheduled_at_end.
        out2 = pb.run([{"id": "p1", "stage": "published", "priority": 2},
                       {"id": "p2", "stage": "compacted", "priority": 1}],
                      [{"tick": 1, "partition": "p1", "kind": "unschedule"}])
        self.assertEqual(out2["metrics"]["scheduled_at_end"], 1)
        self.assertEqual(out2["metrics"]["shared_published"], 1)
        self.assertEqual(out2["metrics"]["outcomes"],
                         {"published_by_job": 1, "unscheduled_mid_run": 1})
        assert_outcome_accounting(self, out2)

    def test_duplicate_unschedule_events_keep_earliest_tick(self):
        scenario = pb.build_scenario(
            [{"id": "p1", "stage": "landed", "priority": 1}],
            [{"tick": 2, "partition": "p1", "kind": "unschedule"},
             {"tick": 5, "partition": "p1", "kind": "unschedule"}])
        fake_report = {
            "status": "idle", "ticks": 5,
            "metrics": {"executed_actions": 1, "execution_failures": 0, "planner_calls": 1,
                        "relinearizations": 0, "simulated_steps": 1},
            "trace": [{"tick": 3, "event": "execute", "id": "p1", "detail": "audit"}],
        }
        summary = pb._agent_summary(scenario, fake_report, frozenset())
        self.assertEqual(summary["wasted_actions"], 1)

    def test_late_events_apply_to_every_strategy_after_it_stops(self):
        partitions = [{"id": "p1", "stage": "quarantined", "priority": 1}]
        events = [{"tick": 4, "partition": "p1", "kind": "operator_publish"}]
        out = pb.run(partitions, events)
        m = out["metrics"]
        self.assertEqual((m["shared_published"], m["bfs_published"], m["frozen_published"]),
                         (1, 1, 1))
        self.assertEqual(m["outcomes"], {"published_externally": 1})
        assert_outcome_accounting(self, out)

    def test_generator_is_seeded(self):
        self.assertEqual(pb.generate_backlog(20, 5), pb.generate_backlog(20, 5))
        self.assertNotEqual(pb.generate_backlog(20, 5), pb.generate_backlog(20, 6))
        self.assertEqual(pb.generate_backlog(3, 1), (
            [{"id": "2026-11-30", "stage": "landed", "priority": 3, "scheduled": True},
             {"id": "2026-11-29", "stage": "compacted", "priority": 2, "scheduled": True},
             {"id": "2026-11-28", "stage": "audited", "priority": 1, "scheduled": True}],
            [{"tick": 2, "partition": "2026-11-30", "kind": "operator_compact"}]))

    def test_agents_agree_reconcile_and_frozen_never_wins_on_random_backlogs(self):
        for seed in range(40):
            for size in (1, 5, 13):
                with self.subTest(seed=seed, size=size):
                    out = pb.run(*pb.generate_backlog(size, seed))
                    st = out["result"]["strategies"]
                    self.assertEqual(st["shared"]["failed_actions"], 0)
                    self.assertEqual(st["shared"]["wasted_actions"], 0)
                    self.assertEqual(st["per_record_bfs"]["failed_actions"], 0)
                    self.assertEqual(st["per_record_bfs"]["wasted_actions"], 0)
                    self.assertEqual(st["shared"]["scheduled_unpublished"],
                                     st["per_record_bfs"]["scheduled_unpublished"])
                    self.assertLessEqual(st["frozen_replay"]["scheduled_published"],
                                         st["shared"]["scheduled_published"])
                    self.assertNotEqual(st["shared"]["status"], "tick_limit")
                    assert_outcome_accounting(self, out)


class PartitionValidationTests(unittest.TestCase):
    base = [{"id": "p1", "stage": "landed", "priority": 1}]

    def bad_partition(self, exc, **changes):
        row = dict(self.base[0], **changes)
        with self.assertRaises(exc):
            pb.run([row])

    def test_collection_types(self):
        for value in ((r for r in self.base), {"p1": 1}, "p1", None, {1, 2}):
            with self.subTest(value=type(value).__name__), self.assertRaises(TypeError):
                pb.run(value)
        with self.assertRaises(ValueError):
            pb.run([])
        with self.assertRaises(TypeError):
            pb.run(["p1"])
        with self.assertRaises(ValueError):
            pb.run([dict(self.base[0], id=f"p{i}") for i in range(pb.MAX_PARTITIONS + 1)])

    def test_field_values(self):
        self.bad_partition(TypeError, id=7)
        self.bad_partition(TypeError, id=["p1"])
        for bad in ("", " p1", "p1 ", "p 1", "p\t1", "x" * 65):
            with self.subTest(id=bad):
                self.bad_partition(ValueError, id=bad)
        self.bad_partition(ValueError, stage="done")
        self.bad_partition(TypeError, stage=["landed"])
        for bad in (True, 1.0, float("nan"), float("inf"), "1", None):
            with self.subTest(priority=bad):
                self.bad_partition(TypeError, priority=bad)
        self.bad_partition(ValueError, priority=10**6)
        self.bad_partition(TypeError, scheduled=1)
        with self.assertRaises(ValueError):
            pb.run([{"id": "p1", "stage": "landed"}])
        with self.assertRaises(ValueError):
            pb.run([dict(self.base[0], owner="x")])
        with self.assertRaises(TypeError):
            pb.run([{**self.base[0], 3: "x"}])
        with self.assertRaises(ValueError):
            pb.run(self.base + self.base)

    def test_events_and_ticks(self):
        good = {"tick": 1, "partition": "p1", "kind": "unschedule"}
        for exc, event in [
            (ValueError, dict(good, partition="p2")),
            (ValueError, dict(good, tick=0)),
            (TypeError, dict(good, tick=True)),
            (TypeError, dict(good, tick=1.5)),
            (ValueError, dict(good, kind="delete")),
            (ValueError, {"tick": 1, "partition": "p1"}),
        ]:
            with self.subTest(event=event), self.assertRaises(exc):
                pb.run(self.base, [event])
        with self.assertRaises(ValueError):
            pb.run(self.base, [good, dict(good, kind="operator_publish")])
        with self.assertRaises(TypeError):
            pb.run(self.base, iter([good]))
        for exc, ticks in [(ValueError, 0), (TypeError, True), (TypeError, float("nan")),
                           (ValueError, pb.MAX_TICKS + 1)]:
            with self.subTest(ticks=ticks), self.assertRaises(exc):
                pb.run(self.base, [], max_ticks=ticks)

    def test_generator_arguments(self):
        for exc, args in [(ValueError, (0, 1)), (TypeError, (True, 1)), (TypeError, (3, 1.0)),
                          (ValueError, (3, -1)), (ValueError, (pb.MAX_PARTITIONS + 1, 1))]:
            with self.subTest(args=args), self.assertRaises(exc):
                pb.generate_backlog(*args)


class PatchRunbookTests(unittest.TestCase):
    def setUp(self):
        self.result = pr.run()
        self.shared = self.result["result"]["strategies"]["shared"]
        self.bfs = self.result["result"]["strategies"]["per_host_bfs"]

    def test_default_metrics_are_exact(self):
        self.assertEqual(self.result["metrics"], {
            "in_window_hosts": 6, "shared_restored": 5, "bfs_restored": 4,
            "shared_rerouted": 1, "shared_reimaged_without_broken_patch": 0,
            "shared_execution_failures": 2, "bfs_execution_failures": 2,
            "shared_stranded": 0, "bfs_stranded": 1, "unreachable": 1,
            "shared_planner_calls": 3, "bfs_planner_calls": 9})

    def test_failure_memory_reroutes_broken_host(self):
        hosts = {h["id"]: h for h in self.result["result"]["hosts"]}
        self.assertEqual(hosts["web-03"]["shared_actions"],
                         ["drain", "patch!failed", "patch!failed", "reimage", "restore"])
        self.assertTrue(hosts["web-03"]["restored_shared"])
        self.assertFalse(hosts["web-03"]["restored_bfs"])
        self.assertEqual(hosts["batch-01"]["shared_actions"], [])
        self.assertEqual(hosts["edge-01"]["shared_actions"], [])
        self.assertEqual(self.shared["status"], "idle")
        self.assertEqual(self.bfs["status"], "repeated_failure")
        self.assertEqual(self.bfs["stranded_hosts"], ["web-03"])
        self.assertEqual((self.shared["abandoned_intentions"], self.shared["ticks"]), (2, 15))

    def test_broken_host_cannot_starve_lower_priority_hosts(self):
        timeline = self.result["result"]["timeline"]
        first_reimage = next(e["tick"] for e in timeline if e["detail"] == "reimage")
        restored_at = {e["id"]: e["tick"] for e in timeline if e["event"] == "fulfilled"}
        self.assertEqual(first_reimage, 13)
        self.assertEqual(restored_at, {"web-01": 3, "web-02": 6, "db-01": 10, "cache-01": 11,
                                       "web-03": 14})
        commits = Counter(e["tick"] for e in timeline if e["event"] == "commit")
        self.assertEqual(sorted(commits.items()), [(1, 5), (12, 1), (13, 1)])
        self.assertEqual(self.shared["max_idle_gap_ticks"], 1)

    def test_without_fallback_shared_planner_also_strands(self):
        m = pr.run(fallback=False)["metrics"]
        self.assertEqual((m["shared_restored"], m["shared_stranded"], m["shared_rerouted"]),
                         (4, 1, 0))

    def test_trailing_failure_ticks_count_toward_max_idle_gap(self):
        """A lowest-priority broken host stalling after its last execute has idle gap 1."""
        out = pr.run([{"id": "h1", "state": "alerting", "priority": 5}],
                     [{"host": "h1", "operation": "patch"}], fallback=False)
        shared = out["result"]["strategies"]["shared"]
        self.assertEqual(shared["ticks"], 3)
        self.assertEqual(shared["executed_actions"], 1)
        self.assertEqual(shared["execution_failures"], 1)
        self.assertEqual(shared["max_idle_gap_ticks"], 1)

    def test_healthy_fleet_uses_primary_patch_path(self):
        out = pr.run(blocked=[])
        s = out["result"]["strategies"]["shared"]
        b = out["result"]["strategies"]["per_host_bfs"]
        self.assertEqual((s["restored"], b["restored"]), (5, 5))
        self.assertEqual((s["execution_failures"], b["execution_failures"]), (0, 0))
        self.assertEqual(s["rerouted_hosts"], [])
        self.assertEqual((s["planner_calls"], b["planner_calls"]), (1, 5))
        # Three alerting hosts (3 steps), one drained (2) and one patched (1).
        self.assertEqual((s["executed_actions"], b["executed_actions"]), (12, 12))

    def test_generated_fleet_reports_exact_collateral_healthy_reimages(self):
        hosts, blocked = pr.generate_fleet(48, 2074)
        self.assertEqual([b["host"] for b in blocked],
                         ["api-021", "cache-023", "api-026", "api-031", "db-032"])
        out = pr.run(hosts, blocked)
        self.assertEqual(out["metrics"], {
            "in_window_hosts": 46, "shared_restored": 45, "bfs_restored": 40,
            "shared_rerouted": 8, "shared_reimaged_without_broken_patch": 3,
            "shared_execution_failures": 11, "bfs_execution_failures": 10,
            "shared_stranded": 0, "bfs_stranded": 5, "unreachable": 1,
            "shared_planner_calls": 10, "bfs_planner_calls": 61})
        self.assertEqual(
            out["result"]["strategies"]["shared"]["reimaged_without_broken_patch"],
            ["db-022", "queue-024", "web-025"])

    def test_large_fleet_collateral_reimages_and_no_fallback_budget_exhaustion(self):
        hosts, blocked = pr.generate_fleet(120, 2146)
        with_fb = pr.run(hosts, blocked, fallback=True)
        self.assertEqual(
            with_fb["result"]["strategies"]["shared"]["reimaged_without_broken_patch"],
            ["api-031", "cache-093", "db-032", "queue-029", "web-030"])
        self.assertEqual(with_fb["metrics"]["shared_reimaged_without_broken_patch"], 5)

        without_fb = pr.run(hosts, blocked, fallback=False)
        shared = without_fb["result"]["strategies"]["shared"]
        self.assertEqual(shared["status"], "budget_exhausted")
        self.assertEqual(without_fb["metrics"]["shared_restored"], 23)
        self.assertEqual(without_fb["metrics"]["bfs_restored"], 93)
        self.assertGreater(without_fb["metrics"]["shared_stranded"], len(blocked))

    def test_host_accounting_on_random_fleets(self):
        for seed in range(30):
            with self.subTest(seed=seed):
                hosts, blocked = pr.generate_fleet(10, seed, 0.3)
                in_window_ids = {h["id"] for h in hosts if h["in_window"]}
                self.assertTrue(all(b["host"] in in_window_ids for b in blocked))
                scenario = pr.build_scenario(hosts, blocked)
                rows = [pr.summarize(scenario, *pr.run_agent(scenario, s)) for s in (True, False)]
                for row in rows:
                    self.assertEqual(row["restored"] + len(row["unreachable_hosts"])
                                     + len(row["stranded_hosts"]), row["in_window_hosts"])
                    self.assertNotEqual(row["status"], "tick_limit")
                self.assertEqual(rows[0]["unreachable_hosts"], rows[1]["unreachable_hosts"])
                self.assertGreaterEqual(rows[0]["restored"], rows[1]["restored"])


class PatchValidationTests(unittest.TestCase):
    base = [{"id": "h1", "state": "alerting", "priority": 1}]

    def test_invalid_hosts(self):
        for exc, hosts in [
            (TypeError, (h for h in self.base)), (ValueError, []), (TypeError, [None]),
            (ValueError, [dict(self.base[0], state="broken")]),
            (TypeError, [dict(self.base[0], priority=False)]),
            (TypeError, [dict(self.base[0], priority=float("inf"))]),
            (TypeError, [dict(self.base[0], in_window="yes")]),
            (ValueError, [dict(self.base[0], id="h 1")]),
            (ValueError, self.base * 2),
            (ValueError, [dict(self.base[0], rack=4)]),
        ]:
            with self.subTest(hosts=hosts), self.assertRaises(exc):
                pr.run(hosts, [])

    def test_invalid_blocked_and_options(self):
        for exc, blocked in [
            (ValueError, [{"host": "h2", "operation": "patch"}]),
            (ValueError, [{"host": "h1", "operation": "reboot"}]),
            (TypeError, [{"host": "h1", "operation": ["patch"]}]),
            (ValueError, [{"host": "h1", "operation": "patch"}] * 2),
            (TypeError, {"host": "h1"}),
        ]:
            with self.subTest(blocked=blocked), self.assertRaises(exc):
                pr.run(self.base, blocked)
        with self.assertRaises(TypeError):
            pr.run(self.base, [], fallback=1)
        with self.assertRaises(ValueError):
            pr.run(self.base, [], max_ticks=-1)
        for exc, fraction in [(ValueError, float("nan")), (ValueError, 1.5),
                              (TypeError, True), (TypeError, "0.1")]:
            with self.subTest(fraction=fraction), self.assertRaises(exc):
                pr.generate_fleet(5, 1, fraction)


class IsolationAndDeterminismTests(unittest.TestCase):
    def test_inputs_are_never_mutated(self):
        partitions = [dict(p) for p in pb.DEFAULT_PARTITIONS]
        events = [dict(e) for e in pb.DEFAULT_EVENTS]
        hosts = [dict(h) for h in pr.DEFAULT_HOSTS]
        blocked = [dict(b) for b in pr.DEFAULT_BLOCKED]
        snapshot = copy.deepcopy((partitions, events, hosts, blocked))
        pb.run(partitions, events)
        pr.run(hosts, blocked)
        self.assertEqual((partitions, events, hosts, blocked), snapshot)

    def test_mutating_inputs_after_validation_has_no_effect(self):
        partitions = [dict(p) for p in pb.DEFAULT_PARTITIONS]
        scenario = pb.build_scenario(partitions, pb.DEFAULT_EVENTS)
        partitions[0]["stage"] = "published"
        partitions.clear()
        self.assertEqual(pb.evaluate(scenario)[0], pb.evaluate(pb.build_scenario())[0])

    def test_mutating_outputs_does_not_leak(self):
        for module in USE_CASES:
            with self.subTest(module=module.SLUG):
                first = module.run()
                expected = copy.deepcopy(first)
                first["metrics"].clear()
                first["result"]["strategies"]["shared"]["status"] = "corrupted"
                first["result"]["timeline"][0]["event"] = "corrupted"
                first["result"]["timeline"].clear()
                self.assertEqual(module.run(), expected)

    def test_nested_outputs_are_not_aliased(self):
        out = pb.run()
        rows = out["result"]["partitions"]
        rows[0]["job_actions"].append("extra")
        self.assertEqual(rows[1]["job_actions"], ["audit", "compact", "publish"])
        strategies = out["result"]["strategies"]
        self.assertIsNot(strategies["shared"]["scheduled_unpublished"],
                         strategies["per_record_bfs"]["scheduled_unpublished"])
        hosts = pr.run()["result"]["hosts"]
        hosts[0]["shared_actions"].append("extra")
        self.assertEqual(hosts[1]["shared_actions"], ["drain", "patch", "restore"])

    def test_agent_trace_is_copied(self):
        scenario = pb.build_scenario()
        agent = Agent(scenario.make_world(), scenario.desires(), operations=pb.OPERATIONS)
        report = agent.run(scenario.max_ticks)
        before = copy.deepcopy(agent.trace)
        report["trace"][0]["event"] = "corrupted"
        report["trace"].clear()
        self.assertEqual(agent.trace, before)

    def test_repeated_runs_are_identical(self):
        self.assertEqual(run_all(), run_all())

    def test_hash_seed_invariance(self):
        outputs = []
        for seed in ("1", "42"):
            proc = run_module("use_cases", "--json", hash_seed=seed)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
            outputs.append(proc.stdout)
        self.assertEqual(outputs[0], outputs[1])


class CoreSubsetOrderTests(unittest.TestCase):
    def test_lazy_order_matches_full_sort(self):
        rng = random.Random(11)
        for trial in range(300):
            n = rng.randint(0, 9)
            desires = [Desire(rng.choice("abcdef") if trial % 3 == 0 else f"d{i}", f"s{i}",
                              facts("x", "c"), facts(f"s{i}", "g"), rng.randint(-2, 3))
                       for i in range(n)]
            rng.shuffle(desires)
            with self.subTest(trial=trial):
                self.assertEqual([tuple(map(id, g)) for g in subsets(desires)],
                                 [tuple(map(id, g)) for g in legacy_subsets(desires)])

    def test_first_group_of_a_large_backlog(self):
        desires = [Desire(f"r{i:03d}", f"r{i:03d}", facts(f"r{i:03d}", "q"),
                          facts(f"r{i:03d}", "done"), i % 3) for i in range(32)]
        groups = subsets(reversed(desires))
        self.assertEqual([d.id for d in next(groups)],
                         ["r002", "r005", "r008", "r011", "r014", "r017"])
        self.assertEqual([d.id for d in next(groups)],
                         ["r002", "r005", "r008", "r011", "r014", "r020"])
        self.assertEqual(sum(1 for _ in subsets(desires[:8])), 2 ** 8 - 1 - 1 - 8)


class CliTests(unittest.TestCase):
    def test_use_cases_cli_json_and_text(self):
        proc = run_module("use_cases", "--json")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout.decode("ascii"))
        self.assertEqual([c["slug"] for c in data["use_cases"]],
                         ["partition_backfill", "patch_runbook"])
        for case in data["use_cases"]:
            self.assertEqual(set(case), {"slug", "title", "summary", "metrics", "result"})
        text = run_module("use_cases", "--only", "patch_runbook")
        self.assertEqual(text.returncode, 0)
        decoded = text.stdout.decode("ascii")
        self.assertIn("shared_restored              5", decoded)
        self.assertNotIn("partition_backfill", decoded)
        self.assertEqual(run_module("use_cases", "--only", "nope").returncode, 2)

    def test_existing_cli_still_works(self):
        proc = run_module("intentions", "--disrupt", "--json")
        self.assertEqual(proc.returncode, 0)
        shared, baseline = json.loads(proc.stdout)
        self.assertEqual((shared["metrics"]["planner_calls"],
                          baseline["metrics"]["planner_calls"]), (1, 4))


class BenchmarkHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = bench.run_benchmarks(runs=2, seed=2026)

    def test_schema_and_timings(self):
        entries = self.report["benchmarks"]
        self.assertEqual([e["slug"] for e in entries], ["partition_backfill", "patch_runbook"])
        for entry in entries:
            for key in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb",
                        "baseline_mean_ms"):
                self.assertTrue(math.isfinite(entry[key]) and entry[key] > 0, key)
            self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])
            self.assertEqual(entry["runs"], 2)
            self.assertEqual(len(entry["scales"]), 3)
            for scale in entry["scales"]:
                for name, stats in scale.items():
                    if isinstance(stats, dict) and "mean_ms" in stats:
                        self.assertGreaterEqual(stats["p95_ms"], stats["p50_ms"], name)
                        self.assertGreater(stats["peak_memory_kb"], 0)
        subset = entries[0]["subset_ordering"]
        self.assertTrue(subset["identical_order"])
        self.assertEqual(subset["requested_runs"], 2)
        self.assertEqual(subset["lazy"]["runs"], 2)
        self.assertEqual(subset["full_sort"]["runs"], 2)
        self.assertGreater(subset["full_sort"]["mean_ms"], subset["lazy"]["mean_ms"])

    def test_quality_metrics_are_deterministic_and_exercise_relinearization(self):
        again = bench.run_benchmarks(runs=1, seed=2026)
        self.assertEqual([[s["quality"] for s in e["scales"]] for e in self.report["benchmarks"]],
                         [[s["quality"] for s in e["scales"]] for e in again["benchmarks"]])
        backfill = self.report["benchmarks"][0]["scales"]
        self.assertEqual([s["partitions"] for s in backfill], [12, 36, 120])
        for scale in backfill:
            q = scale["quality"]
            self.assertEqual(q["published"]["shared"], q["published"]["per_record_bfs"])
            self.assertLessEqual(q["published"]["frozen_replay"], q["published"]["shared"])
            self.assertLessEqual(q["planner_calls"]["shared"], q["planner_calls"]["per_record_bfs"])
            self.assertGreater(q["shared_relinearizations"], 0)

    def test_percentile_and_argument_checks(self):
        self.assertEqual(bench.percentile([5.0, 1.0, 3.0, 2.0, 4.0], 50), 3.0)
        self.assertAlmostEqual(bench.percentile([5.0, 1.0, 3.0, 2.0, 4.0], 95), 4.8)
        self.assertEqual(bench.percentile([7.0], 95), 7.0)
        for kwargs in ({"runs": 0}, {"runs": True}, {"seed": -1}, {"runs": 2.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bench.run_benchmarks(**kwargs)

    def test_cli_and_subset_runs_cap(self):
        proc = run_module("benchmarks.bench_use_cases", "--json", "--runs", "7", "--seed", "3")
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        data = json.loads(proc.stdout.decode("ascii"))
        self.assertEqual(data["config"]["runs"], 7)
        self.assertEqual(data["config"]["seed"], 3)
        subset = data["benchmarks"][0]["subset_ordering"]
        self.assertEqual(subset["lazy"]["runs"], 7)
        self.assertEqual(subset["full_sort"]["runs"], bench.FULL_SORT_MAX_RUNS)
        self.assertEqual(run_module("benchmarks.bench_use_cases", "--runs", "0").returncode, 2)
        self.assertEqual(run_module("benchmarks.bench_use_cases", "--seed", "x").returncode, 2)


if __name__ == "__main__":
    unittest.main()
