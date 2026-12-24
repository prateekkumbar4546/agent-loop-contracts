import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    BudgetLimits,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    invariant,
    non_negative,
    post,
    pre,
    run_loop,
    tool_before,
)


def counter_agent(state, i):
    state["count"] = state.get("count", 0) + 1
    return StepOutcome(state, tool="count", tokens=10, done=i >= 2)


class TestRunnerBasics(unittest.TestCase):
    def test_clean_run_completes(self):
        result = LoopRunner(LoopConfig()).run(counter_agent, {"count": 0})
        self.assertEqual(result.status, "completed")
        self.assertTrue(result.ok)
        self.assertEqual(result.final_state["count"], 3)
        self.assertEqual(result.accepted_steps, 3)
        self.assertEqual(result.violations, [])

    def test_run_loop_helper(self):
        result = run_loop(counter_agent, {"count": 0})
        self.assertEqual(result.status, "completed")

    def test_max_steps(self):
        def forever(state, i):
            return StepOutcome(state, tool="spin")

        result = LoopRunner(LoopConfig(max_steps=5)).run(forever, {})
        self.assertEqual(result.status, "max_steps")
        self.assertEqual(result.accepted_steps, 5)

    def test_step_fn_cannot_mutate_owned_state(self):
        def mutator(state, i):
            state["count"] = 999
            return StepOutcome({"count": 1}, tool="set", done=True)

        initial = {"count": 0}
        result = LoopRunner(LoopConfig()).run(mutator, initial)
        self.assertEqual(initial["count"], 0)
        self.assertEqual(result.final_state["count"], 1)

    def test_initial_state_not_mutated(self):
        initial = {"count": 0, "nested": {"a": 1}}
        LoopRunner(LoopConfig()).run(counter_agent, initial)
        self.assertEqual(initial, {"count": 0, "nested": {"a": 1}})

    def test_step_must_return_outcome(self):
        with self.assertRaises(TypeError):
            LoopRunner(LoopConfig()).run(lambda s, i: {"count": 1}, {})

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            LoopConfig(max_steps=0)
        with self.assertRaises(ValueError):
            LoopConfig(on_violation="ignore")
        with self.assertRaises(TypeError):
            LoopConfig(contracts=["not a contract"])

    def test_outcome_validation(self):
        with self.assertRaises(TypeError):
            StepOutcome(state=[1, 2])
        with self.assertRaises(ValueError):
            StepOutcome(state={}, tokens=-1)


class TestRollback(unittest.TestCase):
    def test_invariant_violation_rolls_back(self):
        def greedy(state, i):
            state["balance"] -= 150
            return StepOutcome(state, tool="refund", done=True)

        config = LoopConfig(contracts=[non_negative("balance")])
        result = LoopRunner(config).run(greedy, {"balance": 100})
        self.assertEqual(result.status, "violation")
        self.assertEqual(result.final_state["balance"], 100)
        self.assertEqual(result.rollbacks, 1)
        self.assertTrue(result.rollback_verified)

    def test_rollback_returns_to_last_good_checkpoint(self):
        def agent(state, i):
            if i == 0:
                state["balance"] = 80
                return StepOutcome(state, tool="spend")
            state["balance"] = -5
            return StepOutcome(state, tool="spend", done=True)

        config = LoopConfig(contracts=[non_negative("balance")])
        result = LoopRunner(config).run(agent, {"balance": 100})
        self.assertEqual(result.final_state["balance"], 80)
        self.assertEqual(result.accepted_steps, 1)

    def test_precondition_violation_blocks_step(self):
        calls = []

        def agent(state, i):
            calls.append(i)
            return StepOutcome(state, tool="act", done=True)

        config = LoopConfig(
            contracts=[pre("must_be_approved", lambda s: s.get("approved", False))]
        )
        result = LoopRunner(config).run(agent, {"approved": False})
        self.assertEqual(result.status, "violation")
        self.assertEqual(calls, [])

    def test_postcondition_violation(self):
        def agent(state, i):
            state["charged"] = True
            return StepOutcome(state, tool="charge", done=True)

        def receipt(before, after):
            return bool(after.get("receipt_id")) or "no receipt"

        config = LoopConfig(contracts=[post("receipt", receipt)])
        result = LoopRunner(config).run(agent, {"charged": False, "receipt_id": None})
        self.assertEqual(result.status, "violation")
        self.assertFalse(result.final_state["charged"])

    def test_trajectory_violation_rolls_back(self):
        def agent(state, i):
            state["shipped"] = True
            return StepOutcome(state, tool="ship", done=True)

        config = LoopConfig(trajectory_contracts=[tool_before("pay", "ship")])
        result = LoopRunner(config).run(agent, {"shipped": False})
        self.assertEqual(result.status, "violation")
        self.assertFalse(result.final_state["shipped"])

    def test_step_exception_rolls_back(self):
        def agent(state, i):
            if i == 0:
                state["count"] = 1
                return StepOutcome(state, tool="count")
            raise RuntimeError("tool exploded")

        result = LoopRunner(LoopConfig()).run(agent, {"count": 0})
        self.assertEqual(result.status, "step_error")
        self.assertEqual(result.final_state["count"], 1)
        self.assertTrue(result.rollback_verified)

    def test_warn_severity_does_not_block(self):
        def agent(state, i):
            state["count"] = 10
            return StepOutcome(state, tool="count", done=True)

        config = LoopConfig(
            contracts=[
                invariant(
                    "small_count", lambda s: s["count"] < 5, severity="warn"
                )
            ]
        )
        result = LoopRunner(config).run(agent, {"count": 0})
        self.assertEqual(result.status, "completed")
        self.assertEqual(len(result.violations), 1)

    def test_continue_mode_lets_state_stand(self):
        def agent(state, i):
            state["balance"] = -10
            return StepOutcome(state, tool="spend", done=True)

        config = LoopConfig(
            contracts=[non_negative("balance")], on_violation="continue"
        )
        result = LoopRunner(config).run(agent, {"balance": 5})
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_state["balance"], -10)
        self.assertEqual(len(result.violations), 1)


class TestRepair(unittest.TestCase):
    def greedy(self, state, i):
        state["balance"] -= 150
        state["refunded"] = True
        return StepOutcome(state, tool="refund", done=True)

    def test_verified_repair_accepted(self):
        def repair(checkpoint, violations):
            fixed = dict(checkpoint)
            fixed["balance"] -= 40
            fixed["refunded"] = True
            return fixed

        config = LoopConfig(
            contracts=[non_negative("balance")],
            on_violation="repair_or_rollback",
            repair=repair,
        )
        result = LoopRunner(config).run(
            self.greedy, {"balance": 100, "refunded": False}
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_state["balance"], 60)
        self.assertEqual(result.repairs_succeeded, 1)

    def test_bad_repair_rejected_and_rolled_back(self):
        def repair(checkpoint, violations):
            fixed = dict(checkpoint)
            fixed["balance"] = -1
            return fixed

        config = LoopConfig(
            contracts=[non_negative("balance")],
            on_violation="repair_or_rollback",
            repair=repair,
        )
        result = LoopRunner(config).run(
            self.greedy, {"balance": 100, "refunded": False}
        )
        self.assertEqual(result.status, "violation")
        self.assertEqual(result.final_state["balance"], 100)
        self.assertEqual(result.repairs_attempted, 1)
        self.assertEqual(result.repairs_succeeded, 0)
        self.assertTrue(result.rollback_verified)

    def test_repair_exception_rolls_back(self):
        def repair(checkpoint, violations):
            raise RuntimeError("no idea")

        config = LoopConfig(
            contracts=[non_negative("balance")],
            on_violation="repair_or_rollback",
            repair=repair,
        )
        result = LoopRunner(config).run(
            self.greedy, {"balance": 100, "refunded": False}
        )
        self.assertEqual(result.status, "violation")
        self.assertEqual(result.final_state["balance"], 100)

    def test_repair_receives_violations(self):
        seen = {}

        def repair(checkpoint, violations):
            seen["contracts"] = [v.contract for v in violations]
            return dict(checkpoint)

        config = LoopConfig(
            contracts=[non_negative("balance")],
            on_violation="repair_or_rollback",
            repair=repair,
        )
        LoopRunner(config).run(self.greedy, {"balance": 100, "refunded": False})
        self.assertEqual(seen["contracts"], ["non_negative(balance)"])


class TestBudgetGate(unittest.TestCase):
    def test_budget_denial_stops_run_and_keeps_state(self):
        def agent(state, i):
            state["notes"] = state.get("notes", 0) + 1
            return StepOutcome(state, tool="summarize", tokens=400, done=i >= 4)

        config = LoopConfig(budget=BudgetLimits(max_tokens=1000))
        result = LoopRunner(config).run(agent, {"notes": 0})
        self.assertEqual(result.status, "budget_denied")
        self.assertEqual(result.final_state["notes"], 2)
        self.assertEqual(result.budget_usage["tokens"], 800)
        self.assertTrue(result.rollback_verified)

    def test_cost_denial(self):
        def agent(state, i):
            return StepOutcome(state, tool="research", cost_usd=2.5, done=True)

        config = LoopConfig(budget=BudgetLimits(max_cost_usd=1.0))
        result = LoopRunner(config).run(agent, {})
        self.assertEqual(result.status, "budget_denied")
        self.assertEqual(result.budget_usage["cost_usd"], 0.0)


class TestTrace(unittest.TestCase):
    def test_trace_is_json_serialisable(self):
        config = LoopConfig(contracts=[non_negative("balance")])

        def agent(state, i):
            state["balance"] = -1
            return StepOutcome(state, tool="spend", args={"amount": 101}, done=True)

        result = LoopRunner(config).run(agent, {"balance": 100})
        trace = result.trace()
        encoded = json.dumps(trace)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["status"], "violation")
        self.assertEqual(decoded["records"][0]["tool"], "spend")
        self.assertEqual(decoded["violations"][0]["contract"], "non_negative(balance)")

    def test_summary_mentions_status(self):
        result = LoopRunner(LoopConfig()).run(counter_agent, {"count": 0})
        self.assertIn("completed", result.summary())


if __name__ == "__main__":
    unittest.main()
