import unittest

from intentions.__main__ import compare
from intentions.agent import Agent
from intentions.domain import Change, REVIEW, documents, facts, transition


class AgentTests(unittest.TestCase):
    def test_three_documents(self):
        runs = compare()
        self.assertEqual(runs, compare())
        self.assertEqual([r["metrics"]["planner_calls"] for r in runs], [1, 3])
        for row in runs:
            self.assertEqual(row["status"], "complete")
            self.assertEqual(row["metrics"]["completed_goals"], 3)
            self.assertEqual(row["metrics"]["executed_actions"], 6)
            self.assertEqual([e["tick"] for e in row["trace"] if e["event"] == "execute"],
                             [1, 2, 3, 4, 5, 6])

    def test_late_binding_is_private(self):
        agent = Agent(*documents())
        agent.tick()
        a, b = agent.intentions["A"], agent.intentions["B"]
        self.assertIs(a.program, b.program)
        self.assertIsNot(a.failed, b.failed)
        self.assertIsNone(b.suffix)
        self.assertEqual(len(a.suffix), 2)
        agent.tick()
        self.assertEqual(len(a.suffix), 1)
        self.assertIsNone(b.suffix)

    def test_disruption_skips_external_work(self):
        shared, baseline = compare(True)
        self.assertEqual(shared["metrics"]["relinearizations"], 1)
        self.assertEqual(baseline["metrics"]["planner_calls"], 4)
        for result in [shared, baseline]:
            self.assertEqual(result["metrics"]["executed_actions"], 5)
            self.assertEqual([e["detail"] for e in result["trace"]
                              if e["event"] == "execute" and e["id"] == "A"],
                             ["review", "archive"])

    def test_external_completion_and_cancellation(self):
        world, goals = documents()
        world.events[2] = Change(facts("B", "archived"),
                                 facts("B", "reviewed") | facts("C", "requested"))
        result = Agent(world, goals).run()
        self.assertEqual(result["metrics"]["abandoned_intentions"], 1)
        self.assertEqual(result["metrics"]["completed_goals"], 2)
        self.assertEqual(result["metrics"]["executed_actions"], 3)

    def test_filter_preserves_reachable_sibling(self):
        world, goals = documents()
        world.state -= facts("A", "raw")
        world.state -= facts("C", "requested")
        result = Agent(world, goals).run()
        self.assertEqual([e["id"] for e in result["trace"] if e["event"] == "commit"], ["B"])
        self.assertEqual(result["metrics"]["completed_goals"], 1)
        world.state |= facts("A", "archived")
        self.assertEqual(Agent(world, goals).run()["metrics"]["planner_calls"], 0)

    def test_recover_after_action_failure_with_alternate_sketch(self):
        world, goals = documents()
        alternate = transition("substitute", "raw", "archived")
        failed = transition("first", "raw", "archived")
        world.blocked = {failed.bind("A")}
        result = Agent(world, goals[:1], operations=(failed, alternate)).run()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["metrics"]["execution_failures"], 1)
        self.assertEqual(result["metrics"]["executed_actions"], 1)
        self.assertEqual(result["trace"][-2]["detail"], "substitute")

    def test_blocked_high_priority_record_cannot_starve_others(self):
        for shared in [False, True]:
            world, goals = documents()
            world.blocked = {REVIEW.bind("A")}
            result = Agent(world, goals, shared=shared).run(max_ticks=10)
            self.assertNotEqual(result["status"], "tick_limit")
            self.assertEqual(result["metrics"]["completed_goals"], 2)
            self.assertEqual(result["metrics"]["execution_failures"], 2)
            self.assertEqual(result["metrics"]["executed_actions"], 3)

    def test_unchanged_failure_terminates(self):
        world, goals = documents()
        world.blocked = {REVIEW.bind("A")}
        result = Agent(world, goals[:1]).run(max_ticks=5)
        self.assertEqual(result["metrics"]["execution_failures"], 1)
        self.assertEqual(result["metrics"]["relinearizations"], 1)
        self.assertEqual(result["ticks"], 2)
        self.assertNotEqual(result["status"], "tick_limit")

    def test_tick_limit(self):
        self.assertEqual(Agent(*documents()).run(max_ticks=1)["status"], "tick_limit")
