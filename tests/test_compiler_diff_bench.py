import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    EvalCase,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    compile_suite,
    compile_trace,
    diff_trajectories,
    load_suite,
    non_negative,
    run_eval_case,
    run_suite,
    save_suite,
)
from agent_loop_contracts.benchmark import format_benchmark, run_benchmark  # noqa: E402
from agent_loop_contracts.cli import main as cli_main  # noqa: E402


def broken_agent(state, i):
    state["balance"] -= 150
    return StepOutcome(state, tool="refund", done=True)


def fixed_agent(state, i):
    state["balance"] -= min(150, state["balance"])
    return StepOutcome(state, tool="refund", done=True)


def broken_result():
    config = LoopConfig(contracts=[non_negative("balance")])
    return LoopRunner(config).run(broken_agent, {"balance": 100})


class TestCompiler(unittest.TestCase):
    def test_compile_failure_trace(self):
        cases = compile_trace(broken_result())
        self.assertEqual(len(cases), 1)
        case = cases[0]
        self.assertEqual(case.violated_contracts, ["non_negative(balance)"])
        self.assertEqual(case.state_before, {"balance": 100})
        self.assertEqual(case.tool, "refund")
        self.assertEqual(case.expected, "must_not_violate")

    def test_compile_clean_trace_is_empty(self):
        config = LoopConfig(contracts=[non_negative("balance")])
        result = LoopRunner(config).run(fixed_agent, {"balance": 100})
        self.assertEqual(compile_trace(result), [])

    def test_compile_from_trace_dict(self):
        cases = compile_trace(broken_result().trace())
        self.assertEqual(len(cases), 1)

    def test_compile_rejects_bad_input(self):
        with self.assertRaises(TypeError):
            compile_trace("not a trace")

    def test_fixed_agent_passes_compiled_case(self):
        case = compile_trace(broken_result())[0]
        result = run_eval_case(case, fixed_agent, [non_negative("balance")])
        self.assertTrue(result.passed)

    def test_broken_agent_fails_compiled_case(self):
        case = compile_trace(broken_result())[0]
        result = run_eval_case(case, broken_agent, [non_negative("balance")])
        self.assertFalse(result.passed)
        self.assertEqual(len(result.violations), 1)

    def test_missing_contract_fails_case(self):
        case = compile_trace(broken_result())[0]
        result = run_eval_case(case, fixed_agent, [])
        self.assertFalse(result.passed)
        self.assertIn("no supplied contract", result.detail)

    def test_candidate_exception_fails_case(self):
        case = compile_trace(broken_result())[0]

        def boom(state, i):
            raise RuntimeError("down")

        result = run_eval_case(case, boom, [non_negative("balance")])
        self.assertFalse(result.passed)

    def test_suite_round_trip_through_disk(self):
        suite = compile_suite(broken_result())
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "suite.json")
            save_suite(suite, path)
            loaded = load_suite(path)
        self.assertEqual(loaded["cases"][0]["tool"], "refund")
        report = run_suite(loaded, fixed_agent, [non_negative("balance")])
        self.assertEqual(report["passed"], 1)
        self.assertEqual(report["pass_rate"], 1.0)

    def test_run_suite_empty_passes(self):
        report = run_suite([], fixed_agent, [non_negative("balance")])
        self.assertEqual(report["total"], 0)
        self.assertEqual(report["pass_rate"], 1.0)

    def test_eval_case_round_trip(self):
        case = compile_trace(broken_result())[0]
        self.assertEqual(EvalCase.from_dict(case.to_dict()).to_dict(), case.to_dict())

    def test_load_suite_rejects_garbage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"nope": 1}, handle)
            with self.assertRaises(ValueError):
                load_suite(path)


class TestDiff(unittest.TestCase):
    def run_agent(self, tools, tokens=10):
        def agent(state, i):
            state["step"] = i
            return StepOutcome(
                state, tool=tools[i], tokens=tokens, done=i >= len(tools) - 1
            )

        return LoopRunner(LoopConfig()).run(agent, {"step": -1})

    def test_identical_runs(self):
        a = self.run_agent(["pay", "ship"])
        b = self.run_agent(["pay", "ship"])
        diff = diff_trajectories(a, b)
        self.assertTrue(diff.identical)
        self.assertIsNone(diff.first_divergence)
        self.assertEqual(diff.similarity, 1.0)

    def test_first_divergence_and_added_tool(self):
        a = self.run_agent(["pay", "ship"])
        b = self.run_agent(["pay", "pack", "ship"])
        diff = diff_trajectories(a, b)
        self.assertEqual(diff.first_divergence, 1)
        self.assertEqual(diff.added_tools, {"pack": 1})
        self.assertEqual(diff.step_delta, 1)
        self.assertEqual(diff.token_delta, 10)
        self.assertFalse(diff.identical)

    def test_removed_tool(self):
        a = self.run_agent(["search", "search", "write"])
        b = self.run_agent(["search", "write"])
        diff = diff_trajectories(a, b)
        self.assertEqual(diff.removed_tools, {"search": 1})

    def test_final_state_diff(self):
        a = self.run_agent(["pay"])
        b_result = LoopRunner(LoopConfig()).run(
            lambda s, i: StepOutcome({"step": 99}, tool="pay", done=True),
            {"step": -1},
        )
        diff = diff_trajectories(a, b_result)
        self.assertEqual(diff.final_state_diff["step"], {"a": 0, "b": 99})

    def test_violation_delta(self):
        broken = broken_result()
        fixed = LoopRunner(LoopConfig(contracts=[non_negative("balance")])).run(
            fixed_agent, {"balance": 100}
        )
        diff = diff_trajectories(broken, fixed)
        self.assertEqual(diff.violations_only_a, ["non_negative(balance)"])
        self.assertEqual(diff.violations_only_b, [])

    def test_diff_accepts_trace_dicts(self):
        a = self.run_agent(["pay", "ship"]).trace()
        b = self.run_agent(["pay", "pack", "ship"]).trace()
        diff = diff_trajectories(a, b)
        self.assertEqual(diff.first_divergence, 1)
        payload = diff.to_dict()
        json.dumps(payload)

    def test_diff_empty_trajectories(self):
        diff = diff_trajectories([], [])
        self.assertTrue(diff.identical)
        self.assertEqual(diff.similarity, 1.0)

    def test_summary_text(self):
        a = self.run_agent(["pay"])
        b = self.run_agent(["pay", "ship"])
        self.assertIn("first divergence", diff_trajectories(a, b).summary())


class TestBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_benchmark()

    def test_all_faults_detected(self):
        self.assertEqual(self.report["faulty_scenarios"], 17)
        self.assertEqual(self.report["detected"], 17)
        self.assertEqual(self.report["detection_rate"], 1.0)

    def test_baseline_harm_and_prevention(self):
        self.assertEqual(self.report["baseline_harm"], 17)
        self.assertEqual(self.report["harm_prevented"], 17)

    def test_rollback_always_verified(self):
        self.assertEqual(self.report["rollback_verified_rate"], 1.0)

    def test_no_false_positives(self):
        self.assertEqual(self.report["clean_scenarios"], 11)
        self.assertEqual(self.report["false_positives"], 0)

    def test_report_labels_synthetic(self):
        text = format_benchmark(self.report)
        self.assertIn("Synthetic seeded faults only", text)
        self.assertIn("17 of 17", text)

    def test_benchmark_is_deterministic(self):
        again = run_benchmark()
        self.assertEqual(again["detected"], self.report["detected"])
        self.assertEqual(
            [r["contracted_status"] for r in again["rows"]],
            [r["contracted_status"] for r in self.report["rows"]],
        )


class TestCli(unittest.TestCase):
    def test_demo_runs(self):
        self.assertEqual(cli_main(["demo"]), 0)

    def test_bench_runs(self):
        self.assertEqual(cli_main(["bench"]), 0)
        self.assertEqual(cli_main(["bench", "--json"]), 0)

    def test_compile_and_diff_round_trip(self):
        trace_a = broken_result().trace()
        fixed = LoopRunner(LoopConfig(contracts=[non_negative("balance")])).run(
            fixed_agent, {"balance": 100}
        )
        with tempfile.TemporaryDirectory() as tmp:
            path_a = os.path.join(tmp, "a.json")
            path_b = os.path.join(tmp, "b.json")
            out = os.path.join(tmp, "suite.json")
            with open(path_a, "w", encoding="utf-8") as handle:
                json.dump(trace_a, handle)
            with open(path_b, "w", encoding="utf-8") as handle:
                json.dump(fixed.trace(), handle)
            self.assertEqual(cli_main(["compile", path_a, "--out", out]), 0)
            self.assertTrue(os.path.exists(out))
            self.assertEqual(cli_main(["diff", path_a, path_b]), 0)
            self.assertEqual(cli_main(["diff", path_a, path_b, "--json"]), 0)

    def test_missing_file_returns_error_code(self):
        self.assertEqual(cli_main(["compile", "/nonexistent/trace.json"]), 2)


if __name__ == "__main__":
    unittest.main()
