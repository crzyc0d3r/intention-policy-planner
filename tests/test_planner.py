import unittest
from dataclasses import replace

from intentions.domain import DOCUMENT_OPS, REVIEW, documents, facts, transition
from intentions.planner import Metrics, bfs, reachable, subsets, synthesize
from intentions.program import compile_sketch


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.world, self.desires = documents()

    def test_shortest_common_program(self):
        metrics = Metrics()
        state = self.world.state
        solution = synthesize(list(self.desires), state, DOCUMENT_OPS, metrics)
        self.assertEqual(solution.program, compile_sketch(DOCUMENT_OPS))
        self.assertEqual(metrics.planner_calls, 1)
        self.assertEqual(metrics.sketch_candidates, 35)
        self.assertGreater(metrics.simulated_steps, 35)

    def test_relaxation_is_only_a_necessary_condition(self):
        d = replace(self.desires[0], goals=facts("A", "raw", "reviewed"))
        self.assertTrue(reachable(d, self.world.state, (REVIEW,)))
        self.assertEqual(synthesize([d], self.world.state, (REVIEW,), Metrics()).verdict,
                         "no_sketch")
        self.assertEqual(bfs(d, self.world.state, (REVIEW,), Metrics()).verdict, "unsolvable")

    def test_budget_exhaustion_is_distinct(self):
        m = Metrics()
        result = synthesize(list(self.desires), self.world.state, DOCUMENT_OPS, m, budget=1)
        self.assertEqual(result.verdict, "budget_exhausted")
        self.assertEqual(m.sketch_candidates, 1)
        self.assertEqual(bfs(self.desires[0], self.world.state, DOCUMENT_OPS, m, 0).verdict,
                         "budget_exhausted")

    def test_priority_and_ties_with_six_desire_cap(self):
        seven = [replace(self.desires[0], id=str(i), priority=int(i == 6)) for i in range(7)]
        first = next(subsets(reversed(seven)))
        self.assertEqual([d.id for d in first], list("012346"))

    def test_subset_after_incompatible_combination(self):
        choice = synthesize(list(self.desires), self.world.state, DOCUMENT_OPS,
                            Metrics(), max_length=2)
        self.assertEqual([d.id for d in choice.desires], ["B", "C"])

    def test_bfs_prefers_a_shortcut_and_terminates_on_cycles(self):
        shortcut = transition("z", "raw", "archived")
        reverse = transition("undo", "reviewed", "raw")
        path = bfs(self.desires[0], self.world.state, (*DOCUMENT_OPS, shortcut), Metrics())
        self.assertEqual(path.actions, (shortcut.bind("A"),))
        self.assertEqual(bfs(self.desires[0], self.world.state, (REVIEW, reverse),
                             Metrics()).verdict, "unsolvable")
