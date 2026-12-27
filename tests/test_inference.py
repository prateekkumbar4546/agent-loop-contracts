import json
import os
import tempfile
import unittest

from agent_loop_contracts import (
    InferenceBudget,
    InferenceGate,
    LoopConfig,
    LoopRunner,
    ModelShape,
    StepOutcome,
    check_inference,
    check_inference_regression,
    compile_inference_regressions,
    evaluate_inference,
    inference_contract,
    seeded_inference_cases,
)
from agent_loop_contracts.cli import main as cli_main

SHAPE = ModelShape(layers=32, kv_heads=8, head_dim=128)


def budget(**overrides):
    values = dict(
        max_prefill_tokens_per_step=4000,
        max_output_tokens_per_step=1000,
        max_context_tokens_per_step=16000,
        max_kv_bytes_per_step=SHAPE.kv_bytes(8000),
        max_latency_ms_per_step=5000,
        max_ms_per_output_token=50,
        max_total_prefill_tokens=10000,
        max_total_output_tokens=3000,
        max_total_latency_ms=20000)
    values.update(overrides)
    return InferenceBudget(**values)


def rec(index, prompt, cached=0, output=100, latency=900,
        tool="model_call"):
    return {"index": index, "tool": tool,
            "args": {"inference": {
                "prompt_tokens": prompt, "cached_tokens": cached,
                "output_tokens": output, "latency_ms": latency}},
            "status": "accepted"}


class ModelShapeTest(unittest.TestCase):
    def test_kv_arithmetic(self):
        # 2 * 32 layers * 8 KV heads * 128 head dim * 2 bytes.
        self.assertEqual(SHAPE.kv_bytes_per_token, 131072)
        self.assertEqual(SHAPE.kv_bytes(8000), 1048576000)
        self.assertEqual(SHAPE.kv_bytes(0), 0)

    def test_sliding_window_caps_estimate(self):
        shape = ModelShape(32, 8, 128, kv_window_tokens=4000)
        self.assertEqual(shape.kv_bytes(20000),
                         shape.kv_bytes(4000))

    def test_fp8_halves_footprint(self):
        shape = ModelShape(32, 8, 128, bytes_per_element=1)
        self.assertEqual(shape.kv_bytes(8000),
                         SHAPE.kv_bytes(8000) // 2)

    def test_shape_round_trip_and_fingerprint(self):
        data = SHAPE.to_dict()
        self.assertEqual(ModelShape.from_dict(data), SHAPE)
        data["layers"] = 16
        with self.assertRaises(ValueError):
            ModelShape.from_dict(data)
        with self.assertRaises(ValueError):
            ModelShape.from_dict({"layers": 32, "kv_heads": 8,
                                  "head_dim": 128, "surprise": 1})

    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            ModelShape(0, 8, 128)
        with self.assertRaises(ValueError):
            ModelShape(32, 8, 128, bytes_per_element=0)
        with self.assertRaises(ValueError):
            SHAPE.kv_bytes(-1)


class BudgetTest(unittest.TestCase):
    def test_budget_must_govern_something(self):
        with self.assertRaises(ValueError):
            InferenceBudget()
        with self.assertRaises(ValueError):
            InferenceBudget(max_prefill_tokens_per_step=0)
        with self.assertRaises(ValueError):
            InferenceBudget(min_cache_hit_rate=1.5)

    def test_budget_round_trip_and_fingerprint(self):
        original = budget(min_cache_hit_rate=0.5,
                          cache_warmup_steps=1)
        self.assertEqual(
            InferenceBudget.from_dict(original.to_dict()), original)
        data = original.to_dict()
        data["max_total_output_tokens"] = 999999
        with self.assertRaises(ValueError):
            InferenceBudget.from_dict(data)

    def test_kv_cap_without_shape_is_declaration_error(self):
        with self.assertRaises(ValueError):
            check_inference([], budget())
        with self.assertRaises(ValueError):
            InferenceGate(budget())
        with self.assertRaises(ValueError):
            inference_contract(budget())


class GateTest(unittest.TestCase):
    def test_plan_refuses_uncached_long_prompt(self):
        gate = InferenceGate(budget(), SHAPE)
        decision = gate.plan(0, 9000, max_output_tokens=100,
                             latency_budget_ms=900)
        self.assertFalse(decision.allowed)
        self.assertIn("prefill_tokens_exceeded",
                      decision.violations)
        self.assertEqual(gate.snapshot()["pending_steps"], [])

    def test_prefix_cache_makes_same_prompt_legal(self):
        gate = InferenceGate(budget(), SHAPE)
        decision = gate.plan(0, 7000, cached_tokens=6500,
                             max_output_tokens=500,
                             latency_budget_ms=2000)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.prefill_tokens, 500)
        self.assertEqual(decision.context_tokens, 7500)
        settled = gate.settle(0, 320, latency_ms=1400)
        self.assertTrue(settled.allowed)
        self.assertEqual(settled.totals["output_tokens"], 320)
        self.assertEqual(settled.totals["prefill_tokens"], 500)

    def test_reservation_blocks_second_plan_until_settle(self):
        gate = InferenceGate(
            budget(max_total_output_tokens=1000), SHAPE)
        self.assertTrue(gate.plan(
            0, 100, max_output_tokens=900,
            latency_budget_ms=900).allowed)
        refused = gate.plan(1, 100, max_output_tokens=200,
                            latency_budget_ms=900)
        self.assertFalse(refused.allowed)
        self.assertIn("total_output_tokens_exceeded",
                      refused.violations)
        # Settling short releases the unused reservation.
        self.assertTrue(gate.settle(0, 100, latency_ms=300).allowed)
        self.assertTrue(gate.plan(
            1, 100, max_output_tokens=200,
            latency_budget_ms=900).allowed)

    def test_cancel_releases_reservation(self):
        gate = InferenceGate(
            budget(max_total_output_tokens=1000), SHAPE)
        gate.plan(0, 100, max_output_tokens=900,
                  latency_budget_ms=900)
        self.assertTrue(gate.cancel(0).allowed)
        self.assertTrue(gate.plan(
            1, 100, max_output_tokens=900,
            latency_budget_ms=900).allowed)
        self.assertFalse(gate.cancel(9).allowed)

    def test_settle_past_plan_named_and_recorded(self):
        gate = InferenceGate(budget(), SHAPE)
        gate.plan(0, 500, max_output_tokens=100,
                  latency_budget_ms=900)
        decision = gate.settle(0, 250, latency_ms=2000)
        self.assertFalse(decision.allowed)
        self.assertIn("output_exceeds_plan", decision.violations)
        self.assertIn("latency_exceeds_plan", decision.violations)
        self.assertEqual(decision.totals["output_tokens"], 250)
        self.assertEqual(decision.totals["latency_ms"], 2000)

    def test_settle_without_plan_refused(self):
        gate = InferenceGate(budget(), SHAPE)
        decision = gate.settle(0, 10, latency_ms=100)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "no_live_plan")

    def test_duplicate_and_regressing_plan_steps_refused(self):
        gate = InferenceGate(budget(), SHAPE)
        gate.plan(2, 100, max_output_tokens=10,
                  latency_budget_ms=100)
        self.assertEqual(gate.plan(
            2, 100, max_output_tokens=10,
            latency_budget_ms=100).kind, "duplicate_plan")
        gate.settle(2, 10, latency_ms=100)
        self.assertEqual(gate.plan(
            1, 100, max_output_tokens=10,
            latency_budget_ms=100).kind, "step_regression")

    def test_cached_exceeding_prompt_refused(self):
        gate = InferenceGate(budget(), SHAPE)
        decision = gate.plan(0, 500, cached_tokens=900,
                             max_output_tokens=10,
                             latency_budget_ms=100)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind,
                         "cached_tokens_exceed_prompt")

    def test_near_limit_warning(self):
        gate = InferenceGate(
            budget(max_total_output_tokens=1000), SHAPE)
        decision = gate.plan(0, 100, max_output_tokens=850,
                             latency_budget_ms=900)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kind, "planned_near_limit")
        self.assertTrue(decision.warnings)

    def test_latency_budget_required_for_total_latency_cap(self):
        gate = InferenceGate(budget(), SHAPE)
        decision = gate.plan(0, 100, max_output_tokens=10)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "missing_latency_budget")


class CheckTest(unittest.TestCase):
    def test_each_cap_names_its_finding(self):
        cases = [
            ([rec(0, 9000)], "prefill_tokens_exceeded"),
            ([rec(0, 500, output=4000)], "output_tokens_exceeded"),
            ([rec(0, 15500, cached=15000, output=1000)],
             "context_tokens_exceeded"),
            ([rec(0, 7900, cached=7800, output=500)],
             "kv_cache_exceeded"),
            ([rec(0, 500, latency=30000)], "latency_exceeded"),
            ([rec(0, 500, output=10, latency=2000)],
             "decode_latency_exceeded"),
        ]
        for records, kind in cases:
            report = check_inference(records, budget(), shape=SHAPE)
            self.assertFalse(report.ok, kind)
            self.assertIn(kind, report.kinds())

    def test_cumulative_cap_reports_crossing_step_only(self):
        records = [rec(i, 4000) for i in range(5)]
        report = check_inference(records, budget(), shape=SHAPE)
        crossings = [f for f in report.findings
                     if f.kind == "total_prefill_tokens_exceeded"]
        self.assertEqual(len(crossings), 1)
        self.assertEqual(crossings[0].step_index, 2)
        self.assertEqual(report.total_prefill_tokens, 20000)

    def test_cache_hit_rate_floor_after_warmup(self):
        floor = InferenceBudget(
            max_prefill_tokens_per_step=4000,
            min_cache_hit_rate=0.5, cache_warmup_steps=1)
        cold_only = check_inference([rec(0, 4000)], floor)
        self.assertTrue(cold_only.ok)
        collapsed = check_inference(
            [rec(0, 4000), rec(1, 4000, cached=100)], floor)
        self.assertIn("cache_hit_rate_below_floor",
                      collapsed.kinds())
        self.assertAlmostEqual(collapsed.cache_hit_rate,
                               100 / 8000)

    def test_missing_latency_is_a_finding_not_a_pass(self):
        record = {"index": 0, "tool": "model_call",
                  "args": {"inference": {"prompt_tokens": 100,
                                         "output_tokens": 10}},
                  "status": "accepted"}
        report = check_inference([record], budget(), shape=SHAPE)
        self.assertIn("missing_latency", report.kinds())

    def test_tools_selection_and_invalid_records(self):
        records = [rec(0, 9000, tool="search"),
                   {"index": 1, "tool": "model_call", "args": {},
                    "status": "accepted"}]
        report = check_inference(records, budget(), shape=SHAPE,
                                 tools=["model_call"])
        self.assertEqual(report.steps_checked, 1)
        self.assertIn("invalid_inference_record", report.kinds())

    def test_ungraded_records_are_ignored(self):
        records = [{"index": 0, "tool": "search", "args": {},
                    "status": "accepted"},
                   rec(1, 500)]
        report = check_inference(records, budget(), shape=SHAPE)
        self.assertTrue(report.ok)
        self.assertEqual(report.steps_checked, 1)
        self.assertEqual(report.peak_context_tokens, 600)

    def test_report_serialises(self):
        report = check_inference([rec(0, 9000)], budget(),
                                 shape=SHAPE)
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["verdict"], "violated")
        self.assertIn("verdict: violated", report.summary())


class RegressionTest(unittest.TestCase):
    def test_violation_compiles_and_replays(self):
        records = [rec(0, 4000), rec(1, 4000), rec(2, 4000)]
        cases = compile_inference_regressions(
            records, budget(), shape=SHAPE)
        self.assertEqual(len(cases), 1)
        case = cases[0]
        self.assertEqual(case["step_index"], 2)
        self.assertEqual(case["totals_before"]["prefill_tokens"],
                         8000)
        replay = check_inference_regression(case)
        self.assertFalse(replay.ok)
        fixed = check_inference_regression(case, usage={
            "prompt_tokens": 4000, "cached_tokens": 3500,
            "output_tokens": 100, "latency_ms": 900})
        self.assertTrue(fixed.ok)

    def test_clean_trace_compiles_to_nothing(self):
        cases = compile_inference_regressions(
            [rec(0, 500)], budget(), shape=SHAPE)
        self.assertEqual(cases, [])


class RunnerAndSeededTest(unittest.TestCase):
    def test_trajectory_contract_rolls_back(self):
        def greedy(state, i):
            state["answered"] = True
            return StepOutcome(
                state, tool="model_call",
                args={"inference": {
                    "prompt_tokens": 9000, "cached_tokens": 0,
                    "output_tokens": 100, "latency_ms": 900}},
                tokens=9100, done=True)

        config = LoopConfig(trajectory_contracts=[
            inference_contract(budget(), shape=SHAPE)])
        result = LoopRunner(config).run(
            greedy, {"answered": False})
        self.assertEqual(result.status, "violation")
        self.assertFalse(result.final_state["answered"])

    def test_seeded_cases(self):
        result = evaluate_inference()
        self.assertEqual(result["caught"], 13)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 9)
        names = [c["name"] for c in seeded_inference_cases()]
        self.assertEqual(len(names), len(set(names)))


class CliTest(unittest.TestCase):
    def test_cli_inference_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trace.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"records": [rec(0, 9000)]}, handle)
            args = ["inference", path,
                    "--max-prefill-tokens-per-step", "4000",
                    "--max-latency-ms-per-step", "5000"]
            self.assertEqual(cli_main(args), 1)
            self.assertEqual(cli_main(args + ["--json"]), 1)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"records": [rec(0, 500)]}, handle)
            self.assertEqual(cli_main(args), 0)

    def test_cli_kv_cap_needs_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trace.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"records": [rec(0, 500)]}, handle)
            code = cli_main(["inference", path,
                             "--max-kv-bytes-per-step", "1000"])
            self.assertEqual(code, 2)
            code = cli_main([
                "inference", path,
                "--max-kv-bytes-per-step", "1048576000",
                "--layers", "32", "--kv-heads", "8",
                "--head-dim", "128"])
            self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
