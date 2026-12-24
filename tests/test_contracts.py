import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts.contracts import (  # noqa: E402
    Contract,
    TrajectoryContract,
    Violation,
    check_contracts,
    check_trajectory,
    errors,
    final_state_has,
    invariant,
    matches,
    max_steps,
    monotonic,
    never_tool_after,
    no_repeated_tool,
    non_negative,
    only_changes,
    post,
    pre,
    requires_keys,
    tool_at_most,
    tool_before,
    total_tokens_at_most,
    unchanged,
    value_in,
    value_in_range,
)


def record(tool, state=None, tokens=0):
    return {"tool": tool, "state_after": state or {}, "tokens": tokens, "cost_usd": 0.0}


class TestContractBasics(unittest.TestCase):
    def test_pass_returns_none(self):
        c = invariant("ok", lambda s: True)
        self.assertIsNone(c.check({"a": 1}))

    def test_false_fails_with_default_message(self):
        c = invariant("never", lambda s: False)
        v = c.check({})
        self.assertEqual(v.contract, "never")
        self.assertIn("never", v.message)

    def test_string_result_is_the_message(self):
        c = invariant("x", lambda s: "specific reason")
        self.assertEqual(c.check({}).message, "specific reason")

    def test_custom_message(self):
        c = invariant("x", lambda s: False, message="custom")
        self.assertEqual(c.check({}).message, "custom")

    def test_exception_fails_closed(self):
        def boom(state):
            raise KeyError("missing")

        v = invariant("boom", boom).check({})
        self.assertIsNotNone(v)
        self.assertIn("KeyError", v.message)

    def test_bad_phase_rejected(self):
        with self.assertRaises(ValueError):
            Contract(name="x", phase="during", predicate=lambda s: True)

    def test_bad_severity_rejected(self):
        with self.assertRaises(ValueError):
            invariant("x", lambda s: True, severity="fatal")

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            invariant("", lambda s: True)

    def test_post_receives_before_and_after(self):
        seen = {}

        def predicate(before, after):
            seen["before"] = before
            seen["after"] = after
            return True

        post("p", predicate).check({"a": 2}, before={"a": 1})
        self.assertEqual(seen, {"before": {"a": 1}, "after": {"a": 2}})

    def test_violation_round_trip(self):
        v = Violation("c", "invariant", "msg", step_index=3, tool="pay")
        self.assertEqual(Violation.from_dict(v.to_dict()), v)

    def test_check_contracts_filters_phases(self):
        contracts = [pre("a", lambda s: False), invariant("b", lambda s: False)]
        violations = check_contracts(contracts, ("pre",), {})
        self.assertEqual([v.contract for v in violations], ["a"])

    def test_errors_filters_warnings(self):
        violations = [
            Violation("a", "invariant", "m", severity="warn"),
            Violation("b", "invariant", "m"),
        ]
        self.assertEqual([v.contract for v in errors(violations)], ["b"])


class TestFactories(unittest.TestCase):
    def test_requires_keys(self):
        c = requires_keys("a", "b")
        self.assertIsNone(c.check({"a": 1, "b": 2}))
        self.assertIn("b", c.check({"a": 1}).message)

    def test_non_negative(self):
        c = non_negative("balance")
        self.assertIsNone(c.check({"balance": 0}))
        self.assertIsNotNone(c.check({"balance": -1}))
        self.assertIsNotNone(c.check({"balance": "lots"}))
        self.assertIsNotNone(c.check({"balance": True}))
        self.assertIsNotNone(c.check({}))

    def test_value_in_range(self):
        c = value_in_range("score", 0.0, 1.0)
        self.assertIsNone(c.check({"score": 0.5}))
        self.assertIsNone(c.check({"score": 1.0}))
        self.assertIsNotNone(c.check({"score": 1.5}))
        self.assertIsNotNone(c.check({"score": None}))

    def test_value_in(self):
        c = value_in("status", ["open", "closed"])
        self.assertIsNone(c.check({"status": "open"}))
        self.assertIsNotNone(c.check({"status": "pending"}))

    def test_matches(self):
        c = matches("receipt", r"rcpt-\d+")
        self.assertIsNone(c.check({"receipt": "rcpt-42"}))
        self.assertIsNotNone(c.check({"receipt": "rcpt-x"}))
        self.assertIsNotNone(c.check({"receipt": 42}))

    def test_unchanged(self):
        c = unchanged("account_id")
        self.assertIsNone(c.check({"account_id": 7}, before={"account_id": 7}))
        self.assertIsNotNone(c.check({"account_id": 8}, before={"account_id": 7}))

    def test_only_changes(self):
        c = only_changes("balance")
        self.assertIsNone(
            c.check({"balance": 5, "id": 1}, before={"balance": 9, "id": 1})
        )
        v = c.check({"balance": 5, "id": 2}, before={"balance": 9, "id": 1})
        self.assertIn("id", v.message)

    def test_only_changes_new_key_counts(self):
        c = only_changes("balance")
        v = c.check({"balance": 5, "extra": 1}, before={"balance": 9})
        self.assertIn("extra", v.message)


class TestTrajectoryContracts(unittest.TestCase):
    def test_max_steps(self):
        c = max_steps(2)
        self.assertIsNone(c.check([record("a"), record("b")]))
        self.assertIsNotNone(c.check([record("a")] * 3))

    def test_no_repeated_tool(self):
        c = no_repeated_tool(2)
        self.assertIsNone(c.check([record("a"), record("a"), record("b")]))
        self.assertIsNotNone(c.check([record("a")] * 3))

    def test_no_repeated_tool_rejects_zero(self):
        with self.assertRaises(ValueError):
            no_repeated_tool(0)

    def test_tool_before(self):
        c = tool_before("pay", "ship")
        self.assertIsNone(c.check([record("pay"), record("ship")]))
        self.assertIsNone(c.check([record("pay")]))
        self.assertIsNotNone(c.check([record("ship"), record("pay")]))

    def test_never_tool_after(self):
        c = never_tool_after("edit", "publish")
        self.assertIsNone(c.check([record("edit"), record("publish")]))
        self.assertIsNotNone(c.check([record("publish"), record("edit")]))

    def test_tool_at_most(self):
        c = tool_at_most("send_email", 2)
        self.assertIsNone(c.check([record("send_email")] * 2))
        self.assertIsNotNone(c.check([record("send_email")] * 3))

    def test_monotonic_increasing(self):
        c = monotonic("progress")
        ok = [record("w", {"progress": 0.2}), record("w", {"progress": 0.5})]
        bad = [record("w", {"progress": 0.5}), record("w", {"progress": 0.2})]
        self.assertIsNone(c.check(ok))
        self.assertIsNotNone(c.check(bad))

    def test_monotonic_decreasing(self):
        c = monotonic("remaining", increasing=False)
        ok = [record("w", {"remaining": 5}), record("w", {"remaining": 3})]
        bad = [record("w", {"remaining": 3}), record("w", {"remaining": 5})]
        self.assertIsNone(c.check(ok))
        self.assertIsNotNone(c.check(bad))

    def test_monotonic_ignores_missing_key(self):
        c = monotonic("progress")
        records = [record("w", {}), record("w", {"progress": 0.5})]
        self.assertIsNone(c.check(records))

    def test_final_state_has(self):
        c = final_state_has("receipt_id")
        self.assertIsNone(c.check([record("pay", {"receipt_id": "r1"})]))
        self.assertIsNotNone(c.check([record("pay", {})]))
        self.assertIsNotNone(c.check([]))

    def test_total_tokens_at_most(self):
        c = total_tokens_at_most(100)
        self.assertIsNone(c.check([record("a", tokens=60), record("b", tokens=40)]))
        self.assertIsNotNone(c.check([record("a", tokens=101)]))

    def test_trajectory_exception_fails_closed(self):
        c = TrajectoryContract("boom", lambda records: 1 / 0)
        self.assertIn("ZeroDivisionError", c.check([]).message)

    def test_check_trajectory_collects_all(self):
        contracts = [max_steps(1), tool_before("pay", "ship")]
        violations = check_trajectory(contracts, [record("ship"), record("ship")])
        self.assertEqual(len(violations), 2)


if __name__ == "__main__":
    unittest.main()
