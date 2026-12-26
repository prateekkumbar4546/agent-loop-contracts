"""Tests for temporal deadline contracts."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    Deadline,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    TrajectoryContract,
    check_deadlines,
    evaluate_deadlines,
    responds_within,
    seeded_deadline_cases,
    state_within,
    tool_by_tokens,
    tool_within,
)
from agent_loop_contracts.cli import main as cli_main  # noqa: E402


def record(index, tool, state=None, tokens=100, status="accepted"):
    return {
        "index": index,
        "tool": tool,
        "args": {},
        "state_before": {},
        "state_after": state if state is not None else {"step": index},
        "tokens": tokens,
        "cost_usd": 0.01,
        "status": status,
    }


def records(tools, tokens=100):
    return [record(i, tool, tokens=tokens) for i, tool in enumerate(tools)]


class ToolWithinTests(unittest.TestCase):
    def test_pending_is_not_violated(self):
        report = check_deadlines(records(["search", "search"]), [tool_within("plan", 5)])
        self.assertTrue(report.ok)
        self.assertEqual(len(report.pending), 1)
        self.assertEqual(report.violated, [])

    def test_on_due_step_satisfies(self):
        report = check_deadlines(
            records(["search", "search", "plan"]), [tool_within("plan", 3)]
        )
        self.assertEqual(len(report.satisfied), 1)
        self.assertEqual(report.satisfied[0].resolved_step, 2)
        self.assertEqual(report.satisfied[0].due_step, 2)

    def test_late_arrival_violates_with_overdue(self):
        report = check_deadlines(
            records(["search", "search", "search", "plan"]),
            [tool_within("plan", 3)],
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.violated[0].overdue_by, 1)
        self.assertIn("arrived late", report.violated[0].message)

    def test_never_arrives_violates_once_bound_passes(self):
        report = check_deadlines(records(["search"] * 3), [tool_within("plan", 3)])
        self.assertFalse(report.ok)
        self.assertIn("never arrived", report.violated[0].message)

    def test_finished_reads_open_obligation_as_missed(self):
        spec = [tool_within("plan", 5)]
        self.assertTrue(check_deadlines(records(["search"]), spec).ok)
        report = check_deadlines(records(["search"]), spec, finished=True)
        self.assertFalse(report.ok)
        self.assertIn("run finished", report.violated[0].message)

    def test_empty_records_pending_then_finished_violated(self):
        spec = [tool_within("plan", 3)]
        self.assertEqual(len(check_deadlines([], spec).pending), 1)
        self.assertFalse(check_deadlines([], spec, finished=True).ok)


class RespondsWithinTests(unittest.TestCase):
    def test_response_on_due_step_satisfies(self):
        report = check_deadlines(
            records(["charge", "search", "receipt"]),
            [responds_within("charge", "receipt", 2)],
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.satisfied[0].trigger_step, 0)
        self.assertEqual(report.satisfied[0].resolved_step, 2)

    def test_response_one_step_late_violates(self):
        report = check_deadlines(
            records(["charge", "search", "search", "receipt"]),
            [responds_within("charge", "receipt", 2)],
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.violated[0].overdue_by, 1)

    def test_response_before_trigger_does_not_count(self):
        report = check_deadlines(
            records(["receipt", "charge", "search", "search", "search"]),
            [responds_within("charge", "receipt", 2)],
        )
        self.assertFalse(report.ok)

    def test_each_trigger_gets_its_own_obligation(self):
        report = check_deadlines(
            records(
                ["charge", "receipt", "charge", "search", "search", "search"]
            ),
            [responds_within("charge", "receipt", 2)],
        )
        self.assertEqual(len(report.satisfied), 1)
        self.assertEqual(len(report.violated), 1)
        self.assertEqual(report.violated[0].trigger_step, 2)

    def test_one_response_may_cover_two_triggers(self):
        report = check_deadlines(
            records(["charge", "charge", "receipt"]),
            [responds_within("charge", "receipt", 2)],
        )
        self.assertTrue(report.ok)
        self.assertEqual(len(report.satisfied), 2)

    def test_no_trigger_is_vacuous_and_says_so(self):
        report = check_deadlines(
            records(["search", "write"]),
            [responds_within("charge", "receipt", 2)],
        )
        self.assertTrue(report.ok)
        self.assertIn("vacuous", report.satisfied[0].message)

    def test_trigger_near_end_is_pending_not_violated(self):
        report = check_deadlines(
            records(["charge", "search"]),
            [responds_within("charge", "receipt", 5)],
        )
        self.assertTrue(report.ok)
        self.assertEqual(len(report.pending), 1)
        finished = check_deadlines(
            records(["charge", "search"]),
            [responds_within("charge", "receipt", 5)],
            finished=True,
        )
        self.assertFalse(finished.ok)


class StateAndTokenTests(unittest.TestCase):
    def test_state_within_boundary(self):
        spec = [state_within("approved", True, 3)]
        on_time = [
            record(0, "search", {"approved": False}),
            record(1, "search", {"approved": False}),
            record(2, "search", {"approved": True}),
        ]
        self.assertTrue(check_deadlines(on_time, spec).ok)
        late = on_time[:2] + [
            record(2, "search", {"approved": False}),
            record(3, "search", {"approved": True}),
        ]
        self.assertFalse(check_deadlines(late, spec).ok)

    def test_state_value_types_kept_distinct(self):
        spec = [state_within("flag", True, 2)]
        ones = [record(0, "search", {"flag": 1}), record(1, "search", {"flag": 1})]
        self.assertFalse(check_deadlines(ones, spec).ok)
        spec = [state_within("count", 1, 2)]
        bools = [
            record(0, "search", {"count": True}),
            record(1, "search", {"count": True}),
        ]
        self.assertFalse(check_deadlines(bools, spec).ok)

    def test_tool_by_tokens_exact_bound_passes(self):
        spec = [tool_by_tokens("approve", 1000)]
        exact = [record(0, "research", tokens=600), record(1, "approve", tokens=400)]
        self.assertTrue(check_deadlines(exact, spec).ok)
        over = [record(0, "research", tokens=600), record(1, "approve", tokens=401)]
        report = check_deadlines(over, spec)
        self.assertFalse(report.ok)
        self.assertEqual(report.violated[0].overdue_by, 1)
        self.assertEqual(report.violated[0].unit, "tokens")

    def test_tool_by_tokens_pending_before_bound(self):
        report = check_deadlines(
            [record(0, "research", tokens=600)], [tool_by_tokens("approve", 1000)]
        )
        self.assertTrue(report.ok)
        self.assertEqual(len(report.pending), 1)

    def test_tool_by_tokens_never_ran(self):
        report = check_deadlines(
            [record(0, "research", tokens=600), record(1, "research", tokens=600)],
            [tool_by_tokens("approve", 1000)],
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.violated[0].overdue_by, 200)


class GradingTests(unittest.TestCase):
    def test_violated_and_denied_steps_do_not_age_deadline(self):
        spec = [tool_within("plan", 2)]
        trace = [
            record(0, "search"),
            record(1, "search", status="denied"),
            record(2, "search", status="violated"),
        ]
        report = check_deadlines(trace, spec)
        self.assertEqual(report.steps_checked, 1)
        self.assertTrue(report.ok)
        graded = check_deadlines(
            trace, spec, include_statuses=("accepted", "denied", "violated")
        )
        self.assertFalse(graded.ok)

    def test_trace_dict_and_step_indexes(self):
        trace = {"records": [record(10, "charge"), record(11, "search"),
                             record(12, "search"), record(13, "search")]}
        report = check_deadlines(trace, [responds_within("charge", "receipt", 2)])
        self.assertFalse(report.ok)
        self.assertEqual(report.violated[0].trigger_step, 10)
        self.assertEqual(report.violated[0].due_step, 12)

    def test_warn_severity_violates_without_failing_ok(self):
        report = check_deadlines(
            records(["search"] * 3), [tool_within("plan", 3, severity="warn")]
        )
        self.assertTrue(report.ok)
        self.assertEqual(len(report.violated), 1)
        self.assertEqual(report.errors, [])

    def test_report_to_dict_and_summary(self):
        report = check_deadlines(records(["search"] * 3), [tool_within("plan", 3)])
        data = report.to_dict()
        self.assertFalse(data["ok"])
        self.assertEqual(data["violated"], 1)
        json.dumps(data)
        self.assertIn("tool_within(plan,3)", report.summary())

    def test_non_deadline_rejected(self):
        with self.assertRaises(TypeError):
            check_deadlines([], [object()])

    def test_factory_validation(self):
        with self.assertRaises(ValueError):
            tool_within("plan", 0)
        with self.assertRaises(ValueError):
            tool_within("", 3)
        with self.assertRaises(ValueError):
            responds_within("charge", "receipt", -1)
        with self.assertRaises(ValueError):
            state_within("", True, 3)
        with self.assertRaises(ValueError):
            tool_by_tokens("approve", -5)
        with self.assertRaises(ValueError):
            tool_within("plan", 3, severity="block")

    def test_deadline_dict_round_trip(self):
        for spec in (
            tool_within("plan", 3),
            state_within("approved", True, 3),
            responds_within("charge", "receipt", 2),
            tool_by_tokens("approve", 1000),
        ):
            restored = Deadline.from_dict(json.loads(json.dumps(spec.to_dict())))
            self.assertEqual(restored.name, spec.name)
            self.assertEqual(restored.kind, spec.kind)
        with self.assertRaises(ValueError):
            Deadline.from_dict({"kind": "whenever"})


class RunnerTests(unittest.TestCase):
    def test_deadline_is_a_trajectory_contract(self):
        self.assertIsInstance(responds_within("charge", "receipt", 2),
                              TrajectoryContract)

    def test_runner_stops_at_confirming_step(self):
        def agent(state, i):
            if i == 0:
                state["charges"] = 1
                return StepOutcome(state, tool="charge", tokens=500)
            return StepOutcome(state, tool="search", tokens=500)

        config = LoopConfig(
            max_steps=20,
            trajectory_contracts=[responds_within("charge", "receipt", 2)],
        )
        result = LoopRunner(config).run(agent, {"charges": 0})
        self.assertEqual(result.status, "violation")
        self.assertEqual(len(result.records), 4)
        self.assertEqual(result.violations[0].step_index, 3)
        self.assertTrue(result.rollback_verified)

    def test_runner_passes_while_pending_and_when_answered(self):
        def agent(state, i):
            tools = ["charge", "search", "receipt"]
            return StepOutcome(state, tool=tools[i], tokens=100, done=i >= 2)

        config = LoopConfig(
            trajectory_contracts=[responds_within("charge", "receipt", 2)]
        )
        result = LoopRunner(config).run(agent, {})
        self.assertEqual(result.status, "completed")
        report = check_deadlines(
            result, [responds_within("charge", "receipt", 2)], finished=True
        )
        self.assertTrue(report.ok)


class SeededAndCliTests(unittest.TestCase):
    def test_seeded_cases(self):
        result = evaluate_deadlines()
        self.assertEqual(result["planted_detected"], result["planted_total"])
        self.assertEqual(result["planted_total"], 8)
        self.assertEqual(result["clean_false_positives"], 0)
        self.assertEqual(result["clean_total"], 8)
        self.assertEqual(len(seeded_deadline_cases()), 16)

    def test_cli_deadlines_exit_codes(self):
        trace = {"records": records(["charge", "search", "search", "search"])}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trace.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(trace, handle)
            code = cli_main(
                ["deadlines", path, "--responds", "charge:receipt:2"]
            )
            self.assertEqual(code, 1)
            code = cli_main(
                ["deadlines", path, "--responds", "charge:receipt:9"]
            )
            self.assertEqual(code, 0)
            code = cli_main(
                ["deadlines", path, "--responds", "charge:receipt:9",
                 "--finished", "--json"]
            )
            self.assertEqual(code, 1)
            code = cli_main(["deadlines", path, "--tool-within", "plan:2"])
            self.assertEqual(code, 1)
            code = cli_main(
                ["deadlines", path, "--tool-by-tokens", "receipt:250"]
            )
            self.assertEqual(code, 1)
            code = cli_main(
                ["deadlines", path, "--state-within", "step=3:4"]
            )
            self.assertEqual(code, 0)

    def test_cli_deadlines_bad_spec(self):
        trace = {"records": records(["search"])}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trace.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(trace, handle)
            self.assertEqual(
                cli_main(["deadlines", path, "--responds", "charge:receipt"]),
                2,
            )
            self.assertEqual(cli_main(["deadlines", path]), 2)

    def test_example_runs(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        proc = subprocess.run(
            [sys.executable, os.path.join(root, "examples", "deadline.py")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("8 of 8 planted misses detected", proc.stdout)


if __name__ == "__main__":
    unittest.main()
