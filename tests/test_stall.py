"""Tests for stall and cycle detection."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    BudgetLimits,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    detect_stalls,
    evaluate_stall_detector,
    no_repeated_tool,
    no_state_cycle,
    no_tool_cycle,
    seeded_stall_cases,
    state_fingerprint,
)
from agent_loop_contracts.cli import main as cli_main  # noqa: E402


def record(index, tool, state, tokens=100, status="accepted"):
    return {
        "index": index,
        "tool": tool,
        "args": {},
        "state_before": {},
        "state_after": state,
        "tokens": tokens,
        "cost_usd": 0.01,
        "status": status,
    }


def records(spec):
    return [record(i, tool, state) for i, (tool, state) in enumerate(spec)]


class FingerprintTests(unittest.TestCase):
    def test_dict_order_ignored(self):
        self.assertEqual(
            state_fingerprint({"a": 1, "b": 2}),
            state_fingerprint({"b": 2, "a": 1}),
        )

    def test_types_kept_distinct(self):
        prints = {
            state_fingerprint({"v": value}) for value in (1, 1.0, True, "1")
        }
        self.assertEqual(len(prints), 4)

    def test_ignore_keys_top_level_only(self):
        self.assertEqual(
            state_fingerprint({"a": 1, "ts": 5}, ignore_keys=["ts"]),
            state_fingerprint({"a": 1, "ts": 9}, ignore_keys=["ts"]),
        )
        self.assertNotEqual(
            state_fingerprint({"a": {"ts": 5}}, ignore_keys=["ts"]),
            state_fingerprint({"a": {"ts": 9}}, ignore_keys=["ts"]),
        )


class DetectStallsTests(unittest.TestCase):
    def test_oscillation_is_stalled(self):
        report = detect_stalls(
            records([("search", {"p": "a"}), ("summarise", {"p": "b"})] * 3)
        )
        self.assertTrue(report.stalled)
        cycles = [f for f in report.findings if f.kind == "state_cycle"]
        self.assertEqual(len(cycles), 2)
        self.assertEqual(cycles[0].period, 2)
        self.assertEqual(report.steps_checked, 6)
        self.assertEqual(report.distinct_states, 2)
        self.assertEqual(report.repeat_steps, 4)
        self.assertEqual(report.repeat_tokens, 400)

    def test_one_revisit_tolerated(self):
        report = detect_stalls(
            records(
                [
                    ("plan", {"node": "a"}),
                    ("search", {"node": "b"}),
                    ("plan", {"node": "a"}),
                    ("write", {"node": "c"}),
                ]
            )
        )
        self.assertFalse(report.stalled)
        self.assertEqual(report.findings, [])

    def test_max_state_repeats_configurable(self):
        spec = records([("poll", {"status": "pending"})] * 3)
        self.assertTrue(detect_stalls(spec).stalled)
        self.assertFalse(detect_stalls(spec, max_state_repeats=3).stalled)

    def test_ignore_keys_reveals_hidden_cycle(self):
        spec = records(
            [
                (tool, {"p": phase, "ts": i})
                for i, (tool, phase) in enumerate(
                    [("search", "a"), ("summarise", "b")] * 3
                )
            ]
        )
        self.assertFalse(detect_stalls(spec).stalled)
        self.assertTrue(detect_stalls(spec, ignore_keys=["ts"]).stalled)

    def test_tool_cycle_warns_without_progress_key(self):
        spec = records(
            [(tool, {"notes": n}) for n, tool in enumerate(["draft", "critique"] * 3)]
        )
        report = detect_stalls(spec)
        self.assertFalse(report.stalled)
        self.assertEqual(len(report.warnings), 1)
        self.assertEqual(report.warnings[0].kind, "tool_cycle")

    def test_tool_cycle_errors_when_progress_stagnant(self):
        spec = records(
            [
                (tool, {"notes": n, "score": 0.6})
                for n, tool in enumerate(["draft", "critique"] * 3)
            ]
        )
        report = detect_stalls(spec, progress_key="score")
        self.assertTrue(report.stalled)

    def test_tool_cycle_info_when_progress_moves(self):
        spec = records(
            [
                (tool, {"notes": n, "score": 0.5 + 0.1 * n})
                for n, tool in enumerate(["draft", "critique"] * 3)
            ]
        )
        report = detect_stalls(spec, progress_key="score")
        self.assertFalse(report.stalled)
        self.assertEqual(report.findings[0].severity, "info")

    def test_same_tool_in_a_row_is_not_a_tool_cycle(self):
        spec = records([("poll", {"attempt": n}) for n in range(6)])
        report = detect_stalls(spec)
        self.assertEqual(report.findings, [])

    def test_denied_and_violated_steps_excluded_by_default(self):
        spec = records([("search", {"p": "a"})] * 2)
        spec.append(record(2, "search", {"p": "a"}, status="violated"))
        self.assertFalse(detect_stalls(spec).stalled)
        included = detect_stalls(
            spec, include_statuses=["accepted", "violated"]
        )
        self.assertTrue(included.stalled)

    def test_accepts_trace_dict_and_run_result(self):
        def loop(state, i):
            state["p"] = "a" if i % 2 == 0 else "b"
            return StepOutcome(
                state, tool="search" if i % 2 == 0 else "summarise", tokens=10
            )

        result = LoopRunner(LoopConfig(max_steps=6)).run(loop, {"p": "start"})
        self.assertTrue(detect_stalls(result).stalled)
        self.assertTrue(detect_stalls(result.trace()).stalled)

    def test_empty_and_single_record(self):
        self.assertFalse(detect_stalls([]).stalled)
        self.assertEqual(detect_stalls([]).novelty_rate, 0.0)
        report = detect_stalls(records([("step", {"a": 1})]))
        self.assertFalse(report.stalled)
        self.assertEqual(report.novelty_rate, 1.0)

    def test_longest_no_new_state(self):
        spec = records(
            [("a", {"p": 1}), ("b", {"p": 2}), ("a", {"p": 1}),
             ("b", {"p": 2}), ("a", {"p": 1})]
        )
        self.assertEqual(detect_stalls(spec).longest_no_new_state, 3)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            detect_stalls([], max_state_repeats=0)
        with self.assertRaises(ValueError):
            detect_stalls([], tool_cycle_repeats=1)
        with self.assertRaises(ValueError):
            detect_stalls([], min_period=3, max_period=2)

    def test_to_dict_is_json_serialisable(self):
        report = detect_stalls(records([("search", {"p": "a"})] * 4))
        json.dumps(report.to_dict())
        self.assertIn("stalled: True", report.summary())


class ContractTests(unittest.TestCase):
    def oscillating(self, state, i):
        if i % 2 == 0:
            state["phase"] = "searched"
            return StepOutcome(state, tool="search", tokens=100)
        state["phase"] = "summarised"
        return StepOutcome(state, tool="summarise", tokens=100)

    def test_no_repeated_tool_misses_oscillation_but_state_cycle_catches(self):
        config = LoopConfig(
            max_steps=20,
            trajectory_contracts=[no_repeated_tool(1)],
            budget=BudgetLimits(max_tokens=100000),
        )
        result = LoopRunner(config).run(self.oscillating, {"phase": "start"})
        self.assertEqual(result.status, "max_steps")

        config = LoopConfig(
            max_steps=20,
            trajectory_contracts=[no_state_cycle()],
            budget=BudgetLimits(max_tokens=100000),
        )
        result = LoopRunner(config).run(self.oscillating, {"phase": "start"})
        self.assertEqual(result.status, "violation")
        self.assertTrue(result.rollback_verified)
        # Stops when the third standing confirms the cycle, step 4,
        # instead of burning all 20 steps of budget.
        self.assertLess(result.budget_usage["tokens"], 1000)

    def test_no_tool_cycle_with_progress_key(self):
        def refine(state, i):
            state["notes"] = i
            return StepOutcome(
                state, tool="draft" if i % 2 == 0 else "critique", tokens=10
            )

        config = LoopConfig(
            max_steps=20,
            trajectory_contracts=[no_tool_cycle(progress_key="score")],
        )
        result = LoopRunner(config).run(refine, {"notes": -1, "score": 0.6})
        self.assertEqual(result.status, "violation")

        def improving(state, i):
            state["notes"] = i
            state["score"] = 0.5 + 0.1 * i
            return StepOutcome(
                state,
                tool="draft" if i % 2 == 0 else "critique",
                tokens=10,
                done=i >= 5,
            )

        result = LoopRunner(config).run(improving, {"notes": -1, "score": 0.4})
        self.assertEqual(result.status, "completed")

    def test_warn_severity_records_without_blocking(self):
        config = LoopConfig(
            max_steps=6,
            trajectory_contracts=[no_state_cycle(severity="warn")],
        )
        result = LoopRunner(config).run(self.oscillating, {"phase": "start"})
        self.assertEqual(result.status, "max_steps")
        self.assertTrue(any(v.severity == "warn" for v in result.violations))

    def test_contract_parameter_validation(self):
        with self.assertRaises(ValueError):
            no_state_cycle(max_repeats=0)
        with self.assertRaises(ValueError):
            no_tool_cycle(repeats=1)
        with self.assertRaises(ValueError):
            no_tool_cycle(min_period=3, max_period=2)


class SeededEvalTests(unittest.TestCase):
    def test_seeded_cases_all_detected_no_false_positives(self):
        result = evaluate_stall_detector()
        self.assertEqual(result["planted_detected"], result["planted_total"])
        self.assertEqual(result["clean_false_positives"], 0)
        self.assertGreaterEqual(result["planted_total"], 7)
        self.assertGreaterEqual(result["clean_total"], 8)

    def test_seeded_cases_are_labelled(self):
        for case in seeded_stall_cases():
            self.assertIn("name", case)
            self.assertIn("planted", case)
            self.assertIn("records", case)


class CliTests(unittest.TestCase):
    def write_trace(self, spec):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        )
        json.dump({"records": spec}, handle)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_stall_command_exit_codes(self):
        stalled = self.write_trace(records([("search", {"p": "a"})] * 4))
        self.assertEqual(cli_main(["stall", stalled]), 1)
        clean = self.write_trace(
            records([("step", {"progress": n}) for n in range(4)])
        )
        self.assertEqual(cli_main(["stall", clean]), 0)

    def test_stall_command_json_and_options(self):
        spec = records(
            [
                (tool, {"p": phase, "ts": i, "score": 0.6})
                for i, (tool, phase) in enumerate(
                    [("draft", "a"), ("critique", "b")] * 3
                )
            ]
        )
        path = self.write_trace(spec)
        self.assertEqual(
            cli_main(
                ["stall", path, "--ignore-keys", "ts",
                 "--progress-key", "score", "--json"]
            ),
            1,
        )

    def test_example_runs(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        proc = subprocess.run(
            [sys.executable, os.path.join(root, "examples", "stall.py")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("planted stalls detected", proc.stdout)


if __name__ == "__main__":
    unittest.main()
