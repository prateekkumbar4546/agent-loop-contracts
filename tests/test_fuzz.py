"""Tests for contract gap fuzzing."""

import json
import unittest

from agent_loop_contracts import (
    evaluate_fuzzer,
    fuzz_contracts,
    fuzz_trajectory,
    invariant,
    mutate_records,
    mutate_state,
    non_negative,
    post,
    seeded_fuzz_cases,
    tool_at_most,
    tool_before,
    unchanged,
    value_in_range,
)


def shipped_unpaid(state):
    return bool(state.get("shipped")) and not state.get("paid")


SEED = {"balance": 50, "paid": True, "shipped": True}


class MutateStateTests(unittest.TestCase):
    def test_excludes_identity_and_duplicates(self):
        mutations = mutate_state({"a": 1, "b": True})
        states = [state for _, state in mutations]
        # Identity excluded, with types kept distinct: {"a": True}
        # is a mutation, {"a": 1, "b": True} itself is not.
        self.assertFalse(any(
            len(s) == 2 and type(s.get("a")) is int and s["a"] == 1
            and s.get("b") is True
            for s in states
        ))
        frozen = [json.dumps(s, sort_keys=True, default=str) for s in states]
        self.assertEqual(len(frozen), len(set(frozen)))

    def test_covers_removal_flip_and_boundaries(self):
        states = [state for _, state in mutate_state(SEED)]
        self.assertIn({"balance": 50, "shipped": True}, states)
        self.assertTrue(any(s.get("paid") is False for s in states))
        self.assertTrue(any(s.get("balance") == -1 for s in states))
        self.assertTrue(any(s.get("balance") == 10 ** 9 for s in states))
        self.assertTrue(any("__fuzz_probe__" in s for s in states))

    def test_does_not_modify_input(self):
        state = {"items": [1, 2], "balance": 5}
        mutate_state(state)
        self.assertEqual(state, {"items": [1, 2], "balance": 5})

    def test_rejects_non_dict(self):
        with self.assertRaises(TypeError):
            mutate_state([1, 2])

    def test_string_and_container_mutations(self):
        states = [s for _, s in mutate_state({"name": "pay", "tags": ["a"]})]
        self.assertTrue(any(s.get("name") == "" for s in states))
        self.assertTrue(any(s.get("tags") == [] for s in states))


class FuzzContractsTests(unittest.TestCase):
    def test_finds_planted_gap_and_shrinks_it(self):
        report = fuzz_contracts(
            [non_negative("balance")], [SEED], shipped_unpaid,
            iterations=150,
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.gaps, 1)
        finding = report.findings[0]
        self.assertTrue(shipped_unpaid(finding.state))
        # Shrunk: removing any surviving key kills the gap, and the
        # irrelevant balance key is gone or simplified to zero.
        self.assertNotIn("paid", finding.state)
        for key in list(finding.state):
            trial = {k: v for k, v in finding.state.items() if k != key}
            self.assertFalse(
                shipped_unpaid(trial)
                and non_negative("balance").check(trial) is None,
                "key %r should be load-bearing" % key,
            )

    def test_clean_contract_set_reports_no_gap(self):
        guard = invariant(
            "paid_before_ship",
            lambda s: not s.get("shipped") or bool(s.get("paid"))
            or "shipped before payment",
        )
        report = fuzz_contracts([guard], [SEED], shipped_unpaid,
                                iterations=150)
        self.assertTrue(report.ok)
        self.assertGreater(report.forbidden_seen, 0)
        self.assertEqual(report.blocked, report.forbidden_seen)

    def test_seed_itself_can_be_the_gap(self):
        report = fuzz_contracts(
            [], [{"shipped": True, "paid": False}], shipped_unpaid,
            iterations=10,
        )
        self.assertGreaterEqual(report.gaps, 1)
        self.assertEqual(report.findings[0].mutation, "seed state itself")

    def test_deterministic_for_a_seed(self):
        first = fuzz_contracts([non_negative("balance")], [SEED],
                               shipped_unpaid, iterations=150, seed=3)
        second = fuzz_contracts([non_negative("balance")], [SEED],
                                shipped_unpaid, iterations=150, seed=3)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_warn_severity_does_not_close_a_gap(self):
        warn = invariant(
            "paid_before_ship",
            lambda s: not s.get("shipped") or bool(s.get("paid")),
            severity="warn",
        )
        report = fuzz_contracts([warn], [SEED], shipped_unpaid,
                                iterations=60)
        self.assertFalse(report.ok)

    def test_postcondition_graded_on_seed_transition(self):
        report = fuzz_contracts(
            [unchanged("account_id")],
            [{"account_id": "a1", "balance": 50}],
            lambda s: s.get("account_id") not in (None, "a1"),
            iterations=80,
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.blocked, report.forbidden_seen)

    def test_oracle_errors_are_counted_not_gaps(self):
        def broken(state):
            raise RuntimeError("oracle bug")

        report = fuzz_contracts([non_negative("balance")], [SEED],
                                broken, iterations=40)
        self.assertTrue(report.ok)
        self.assertEqual(report.oracle_errors, report.candidates)
        self.assertEqual(report.forbidden_seen, 0)

    def test_iteration_budget_is_a_cap(self):
        report = fuzz_contracts([non_negative("balance")], [SEED],
                                shipped_unpaid, iterations=25)
        self.assertLessEqual(report.candidates, 25)
        self.assertTrue(report.budget_exhausted)

    def test_max_findings_stops_search(self):
        report = fuzz_contracts(
            [], [{"discount_pct": 10, "balance": 50}],
            lambda s: isinstance(s.get("discount_pct"), (int, float))
            and s["discount_pct"] > 100,
            iterations=500, max_findings=1, shrink=False,
        )
        self.assertEqual(report.gaps, 1)
        self.assertLess(report.candidates, 500)

    def test_no_shrink_keeps_candidate(self):
        report = fuzz_contracts(
            [non_negative("balance")], [SEED], shipped_unpaid,
            iterations=60, shrink=False,
        )
        self.assertTrue(all(not f.shrunk for f in report.findings))

    def test_validation(self):
        with self.assertRaises(ValueError):
            fuzz_contracts([], [], shipped_unpaid)
        with self.assertRaises(ValueError):
            fuzz_contracts([], [SEED], shipped_unpaid, iterations=0)
        with self.assertRaises(TypeError):
            fuzz_contracts([], [["not-a-dict"]], shipped_unpaid)

    def test_report_is_json_serialisable(self):
        report = fuzz_contracts([non_negative("balance")], [SEED],
                                shipped_unpaid, iterations=60)
        json.dumps(report.to_dict())
        self.assertIn("contract gap", report.summary())

    def test_multiple_seeds(self):
        report = fuzz_contracts(
            [value_in_range("discount_pct", 0, 100)],
            [{"discount_pct": 10}, {"discount_pct": 20, "paid": True}],
            lambda s: bool(s.get("shipped")) and not s.get("paid"),
            iterations=80,
        )
        # Neither seed ships, but adding keys cannot invent shipped,
        # so no gap is reachable from these seeds.
        self.assertTrue(report.ok)


class FuzzTrajectoryTests(unittest.TestCase):
    def test_mutate_records_covers_drop_duplicate_rename(self):
        records = [{"tool": "pay"}, {"tool": "ship"}]
        mutated = [rs for _, rs in mutate_records(records)]
        tool_lists = [[r["tool"] for r in rs] for rs in mutated]
        self.assertIn(["ship"], tool_lists)
        self.assertIn(["pay", "pay", "ship"], tool_lists)
        self.assertIn(["ship", "pay"], tool_lists)
        self.assertIn(["pay", "ship", "ship"], tool_lists)

    def test_finds_duplicate_refund_gap(self):
        report = fuzz_trajectory(
            [tool_before("pay", "ship")],
            [{"tool": "pay"}, {"tool": "refund", "args": {"amount": 50}}],
            lambda rs: sum(1 for r in rs if r["tool"] == "refund") >= 2,
            iterations=120,
        )
        self.assertFalse(report.ok)
        finding = report.findings[0]
        tools = [r["tool"] for r in finding.records]
        self.assertEqual(tools.count("refund"), 2)
        # Shrunk to just the two refunds: pay was not load-bearing.
        self.assertEqual(len(finding.records), 2)

    def test_refund_cap_closes_the_gap(self):
        report = fuzz_trajectory(
            [tool_at_most("refund", 1)],
            [{"tool": "pay"}, {"tool": "refund", "args": {"amount": 50}}],
            lambda rs: sum(1 for r in rs if r["tool"] == "refund") >= 2,
            iterations=120,
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.blocked, report.forbidden_seen)
        self.assertGreater(report.forbidden_seen, 0)

    def test_argument_mutation_reaches_gap(self):
        report = fuzz_trajectory(
            [tool_at_most("charge", 3)],
            [{"tool": "charge", "args": {"amount": 50}}],
            lambda rs: any(
                isinstance((r.get("args") or {}).get("amount"), (int, float))
                and r["args"]["amount"] > 1000
                for r in rs
            ),
            iterations=120,
        )
        self.assertFalse(report.ok)

    def test_validation(self):
        with self.assertRaises(ValueError):
            fuzz_trajectory([], [], lambda rs: False)
        with self.assertRaises(ValueError):
            fuzz_trajectory([], [{"tool": "pay"}], lambda rs: False,
                            iterations=0)

    def test_report_is_json_serialisable(self):
        report = fuzz_trajectory(
            [], [{"tool": "refund"}],
            lambda rs: sum(1 for r in rs if r["tool"] == "refund") >= 2,
            iterations=60,
        )
        json.dumps(report.to_dict())
        self.assertFalse(report.ok)


class SeededEvaluationTests(unittest.TestCase):
    def test_seeded_cases_shape(self):
        cases = seeded_fuzz_cases()
        planted = [c for c in cases if c["planted_gap"]]
        clean = [c for c in cases if not c["planted_gap"]]
        self.assertEqual(len(planted), 7)
        self.assertEqual(len(clean), 6)

    def test_evaluation_detects_planted_and_spares_clean(self):
        result = evaluate_fuzzer()
        self.assertEqual(result["planted_detected"],
                         result["planted_total"])
        self.assertEqual(result["clean_false_positives"], 0)
        self.assertEqual(len(result["details"]), 13)


if __name__ == "__main__":
    unittest.main()
