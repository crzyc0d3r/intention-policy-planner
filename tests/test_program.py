import unittest

from intentions.domain import ARCHIVE, DOCUMENT_OPS, REVIEW, Operation, documents, facts
from intentions.program import Apply, End, Guard, compile_sketch, linearize


class ProgramTests(unittest.TestCase):
    def setUp(self):
        self.world, self.desires = documents()
        self.program = compile_sketch(DOCUMENT_OPS)

    def run_on_a(self, program, **kwargs):
        return linearize(program, self.desires[0], self.world.state, **kwargs)

    def test_pure_execution(self):
        before = self.world.state
        for d, count in zip(self.desires, [3, 2, 1]):
            result = linearize(self.program, d, self.world.state)
            self.assertEqual(result.verdict, "ok")
            self.assertEqual(len(result.actions), count)
            self.assertTrue(all(action.focus == d.subject for action in result.actions))
        self.assertEqual(self.world.state, before)

    def test_guard_skips_completed_result_even_if_still_applicable(self):
        state = self.world.state | facts("A", "reviewed")
        result = linearize(self.program, self.desires[0], state)
        self.assertEqual([a.op.name for a in result.actions], ["format", "archive"])

    def test_nonapplicable_operation_is_no_op(self):
        result = self.run_on_a((Apply(ARCHIVE), *self.program))
        self.assertEqual([a.op for a in result.actions], list(DOCUMENT_OPS))

    def test_reject_bad_control_flow(self):
        for program, expected in [
            ((Guard("raw", 0), End()), "loop"),
            ((Guard("raw", -1), End()), "malformed_jump"),
            ((Guard("absent", 5), End()), "malformed_jump"),
            ((Apply(REVIEW),), "missing_end"),
            ((End(),), "wrong_end"),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(self.run_on_a(program).verdict, expected)
        self.assertEqual(self.run_on_a(self.program, limit=2).verdict, "step_limit")

    def test_failed_suffix_is_snapshot_specific(self):
        result = self.run_on_a(self.program)
        failed = {(self.world.state, result.actions)}
        self.assertEqual(self.run_on_a(self.program, failed=failed).verdict, "repeated_failure")
        changed = self.world.state | facts("X", "new")
        self.assertEqual(linearize(self.program, self.desires[0], changed, failed).verdict, "ok")

    def test_action_contracts(self):
        with self.assertRaises(ValueError):
            Operation("invalid", set(), {"p"}, {"p"}, "p")
        with self.assertRaises(ValueError):
            ARCHIVE.bind("A").apply(self.world.state)
        with self.assertRaises(ValueError):
            compile_sketch((REVIEW,) * 5)
