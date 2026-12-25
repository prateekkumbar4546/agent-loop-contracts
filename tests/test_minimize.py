import copy
import unittest

from agent_loop_contracts import (
    LoopConfig,
    LoopRunner,
    StepOutcome,
    compile_minimized,
    evaluate_minimizer,
    invariant,
    minimize_counterexample,
    monotonic,
    non_negative,
    run_eval_case,
    tool_before,
    unchanged,
)


def long_failing_trace(clean_steps=20):
    """Many clean steps, then one refund that breaks the balance rule."""

    def step(state, i):
        if i < clean_steps:
            state["progress"] = i + 1
            state["note"] = "step %d" % i
            return StepOutcome(state, tool="work", tokens=10)
        state["balance"] -= 150
        state["refunded"] = True
        return StepOutcome(state, tool="refund", tokens=10, done=True)

    config = LoopConfig(
        contracts=[non_negative("balance")],
        on_violation="continue",
        max_steps=clean_steps + 5,
    )
    initial = {
        "balance": 100,
        "refunded": False,
        "progress": 0,
        "note": "start",
        "account_id": "acct-123",
        "region": "eu",
    }
    return LoopRunner(config).run(step, initial)


class StepRemovalTests(unittest.TestCase):
    def test_long_trace_shrinks_to_the_violating_step(self):
        result = long_failing_trace(20)
        minimized = minimize_counterexample(result, [non_negative("balance")])
        self.assertEqual(minimized.original_steps, 21)
        self.assertEqual(minimized.minimized_steps, 1)
        self.assertTrue(minimized.reproduced)
        self.assertTrue(minimized.one_minimal)
        self.assertEqual(minimized.records[-1]["tool"], "refund")
        self.assertAlmostEqual(minimized.step_reduction, 20 / 21)

    def test_removed_indices_are_reported(self):
        minimized = minimize_counterexample(
            long_failing_trace(5), [non_negative("balance")]
        )
        self.assertEqual(minimized.removed_step_indices, [0, 1, 2, 3, 4])

    def test_order_of_surviving_steps_is_preserved(self):
        # A trajectory rule needs both steps, in order.
        def step(state, i):
            if i == 0:
                return StepOutcome(state, tool="ship")
            if i == 1:
                return StepOutcome(state, tool="pay", done=True)
            return StepOutcome(state, tool="work")

        config = LoopConfig(
            trajectory_contracts=[tool_before("pay", "ship")],
            on_violation="continue",
        )
        result = LoopRunner(config).run(step, {"paid": False})
        minimized = minimize_counterexample(
            result, [], [tool_before("pay", "ship")]
        )
        self.assertEqual(
            [r["tool"] for r in minimized.records], ["ship"]
        )
        self.assertTrue(minimized.one_minimal)

    def test_monotonic_pair_is_kept_together(self):
        def step(state, i):
            state["progress"] = [1, 2, 3, 2, 4][i]
            return StepOutcome(state, tool="work", done=(i == 4))

        config = LoopConfig(
            trajectory_contracts=[monotonic("progress")],
            on_violation="continue",
        )
        result = LoopRunner(config).run(step, {"progress": 0})
        minimized = minimize_counterexample(result, [], [monotonic("progress")])
        self.assertEqual(minimized.minimized_steps, 2)
        values = [r["state_after"]["progress"] for r in minimized.records]
        self.assertGreater(values[0], values[1])
        self.assertTrue(minimized.one_minimal)

    def test_already_minimal_trace_is_unchanged(self):
        result = long_failing_trace(0)
        minimized = minimize_counterexample(result, [non_negative("balance")])
        self.assertEqual(minimized.minimized_steps, 1)
        self.assertEqual(minimized.step_reduction, 0.0)
        self.assertTrue(minimized.one_minimal)

    def test_trace_dict_input_is_accepted(self):
        trace = long_failing_trace(3).trace()
        minimized = minimize_counterexample(trace, [non_negative("balance")])
        self.assertEqual(minimized.minimized_steps, 1)

    def test_input_trace_is_not_mutated(self):
        result = long_failing_trace(4)
        before = copy.deepcopy(result.trace())
        minimize_counterexample(result, [non_negative("balance")])
        self.assertEqual(result.trace(), before)

    def test_deterministic_across_runs(self):
        first = minimize_counterexample(
            long_failing_trace(8), [non_negative("balance")]
        )
        second = minimize_counterexample(
            long_failing_trace(8), [non_negative("balance")]
        )
        self.assertEqual(first.to_dict(), second.to_dict())


class StateShrinkTests(unittest.TestCase):
    def test_irrelevant_state_keys_are_removed(self):
        minimized = minimize_counterexample(
            long_failing_trace(3), [non_negative("balance")]
        )
        record = minimized.records[-1]
        self.assertEqual(set(record["state_after"]), {"balance"})
        self.assertLess(
            minimized.minimized_state_keys, minimized.original_state_keys
        )

    def test_balance_value_shrinks_towards_zero_but_stays_negative(self):
        minimized = minimize_counterexample(
            long_failing_trace(0), [non_negative("balance")]
        )
        balance = minimized.records[-1]["state_after"]["balance"]
        self.assertLess(balance, 0)
        self.assertGreater(balance, -50)

    def test_removing_the_failing_key_is_not_reproduction(self):
        # A missing balance also fails non_negative, but it is a
        # different bug. The minimiser must keep the negative value.
        minimized = minimize_counterexample(
            long_failing_trace(0), [non_negative("balance")]
        )
        self.assertIn("balance", minimized.records[-1]["state_after"])
        self.assertLess(minimized.records[-1]["state_after"]["balance"], 0)

    def test_shrink_state_can_be_disabled(self):
        minimized = minimize_counterexample(
            long_failing_trace(2),
            [non_negative("balance")],
            shrink_state=False,
        )
        self.assertIn("account_id", minimized.records[-1]["state_after"])

    def test_postcondition_keys_that_matter_are_kept(self):
        def step(state, i):
            if i == 0:
                state["account_id"] = "other"
                state["noise"] = "x" * 40
                return StepOutcome(state, tool="edit", done=True)
            return StepOutcome(state, tool="work")

        config = LoopConfig(
            contracts=[unchanged("account_id")], on_violation="continue"
        )
        result = LoopRunner(config).run(
            step, {"account_id": "acct-1", "noise": ""}
        )
        minimized = minimize_counterexample(result, [unchanged("account_id")])
        record = minimized.records[-1]
        self.assertEqual(record["state_before"]["account_id"], "acct-1")
        self.assertEqual(record["state_after"]["account_id"], "other")
        self.assertTrue(minimized.one_minimal)


class TargetSelectionTests(unittest.TestCase):
    def _two_rule_trace(self):
        def step(state, i):
            state["balance"] = -5
            state["stock"] = -2
            return StepOutcome(state, tool="refund", done=True)

        config = LoopConfig(
            contracts=[non_negative("balance"), non_negative("stock")],
            on_violation="continue",
        )
        return LoopRunner(config).run(step, {"balance": 10, "stock": 3})

    def test_contract_name_selects_one_rule(self):
        contracts = [non_negative("balance"), non_negative("stock")]
        minimized = minimize_counterexample(
            self._two_rule_trace(),
            contracts,
            contract_name="non_negative(stock)",
        )
        self.assertEqual(minimized.contract_names, ["non_negative(stock)"])
        self.assertIn("stock", minimized.records[-1]["state_after"])
        self.assertNotIn("balance", minimized.records[-1]["state_after"])

    def test_unknown_contract_name_raises(self):
        with self.assertRaises(ValueError):
            minimize_counterexample(
                self._two_rule_trace(),
                [non_negative("balance")],
                contract_name="non_negative(missing)",
            )

    def test_clean_trace_raises(self):
        def step(state, i):
            return StepOutcome(state, tool="work", done=True)

        result = LoopRunner(
            LoopConfig(contracts=[non_negative("balance")])
        ).run(step, {"balance": 5})
        with self.assertRaises(ValueError):
            minimize_counterexample(result, [non_negative("balance")])

    def test_wrong_contracts_raise_instead_of_faking(self):
        with self.assertRaises(ValueError):
            minimize_counterexample(
                long_failing_trace(2), [non_negative("stock")]
            )

    def test_empty_records_raise(self):
        trace = {"records": [], "violations": [], "status": "completed"}
        with self.assertRaises(ValueError):
            minimize_counterexample(trace, [non_negative("balance")])

    def test_bad_budget_raises(self):
        with self.assertRaises(ValueError):
            minimize_counterexample(
                long_failing_trace(1),
                [non_negative("balance")],
                max_evaluations=0,
            )

    def test_tiny_budget_still_reproduces_but_not_one_minimal(self):
        minimized = minimize_counterexample(
            long_failing_trace(10),
            [non_negative("balance")],
            max_evaluations=3,
        )
        self.assertTrue(minimized.reproduced)
        self.assertFalse(minimized.one_minimal)
        self.assertLessEqual(minimized.evaluations, 3)

    def test_warn_violations_are_not_counterexamples(self):
        warn = invariant(
            "soft", lambda s: s["balance"] > 1000, severity="warn"
        )

        def step(state, i):
            return StepOutcome(state, tool="work", done=True)

        result = LoopRunner(LoopConfig(contracts=[warn])).run(
            step, {"balance": 5}
        )
        with self.assertRaises(ValueError):
            minimize_counterexample(result, [warn])


class CompileAndEvalTests(unittest.TestCase):
    def test_compile_minimized_makes_a_small_eval_case(self):
        minimized = minimize_counterexample(
            long_failing_trace(6), [non_negative("balance")]
        )
        case = compile_minimized(minimized)
        self.assertEqual(case.violated_contracts, ["non_negative(balance)"])
        self.assertEqual(case.tool, "refund")
        self.assertNotIn("account_id", case.state_before)

    def test_compiled_case_fails_bad_step_and_passes_fixed_step(self):
        minimized = minimize_counterexample(
            long_failing_trace(6), [non_negative("balance")]
        )
        case = compile_minimized(minimized)
        contracts = [non_negative("balance")]

        def bad(state, i):
            state["balance"] = -10
            return StepOutcome(state, tool="refund", done=True)

        def fixed(state, i):
            state["balance"] = max(0, state.get("balance", 0) - 10)
            return StepOutcome(state, tool="refund", done=True)

        self.assertFalse(run_eval_case(case, bad, contracts).passed)
        self.assertTrue(run_eval_case(case, fixed, contracts).passed)

    def test_evaluate_minimizer_reports_totals_and_failures(self):
        cases = [
            {
                "trace": long_failing_trace(9),
                "contracts": [non_negative("balance")],
            },
            {
                "trace": long_failing_trace(4),
                "contracts": [non_negative("balance")],
            },
            {
                "trace": {"records": [], "violations": []},
                "contracts": [non_negative("balance")],
            },
        ]
        report = evaluate_minimizer(cases)
        self.assertEqual(report["cases"], 3)
        self.assertEqual(report["minimized"], 2)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["reproduced"], 2)
        self.assertEqual(report["one_minimal"], 2)
        self.assertEqual(report["original_steps"], 15)
        self.assertEqual(report["minimized_steps"], 2)
        self.assertGreater(report["step_reduction"], 0.8)

    def test_summary_and_dict_are_serialisable(self):
        import json

        minimized = minimize_counterexample(
            long_failing_trace(2), [non_negative("balance")]
        )
        json.dumps(minimized.to_dict())
        self.assertIn("1-minimal: True", minimized.summary())


if __name__ == "__main__":
    unittest.main()
