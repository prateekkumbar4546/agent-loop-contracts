"""Tests for contract composition."""

import unittest

from agent_loop_contracts import (
    CompositeContract,
    CompositeTrajectoryContract,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    all_of,
    any_of,
    at_least,
    contract_coverage,
    evaluate_composition,
    exactly_one,
    implies,
    invariant,
    none_of,
    post,
    pre,
    seeded_composition_cases,
    tool_before,
)


def flag(key, **kw):
    return invariant(key, lambda s: bool(s.get(key)) or "%s is not set" % key, **kw)


def broken(name="broken"):
    def predicate(state):
        raise RuntimeError("lookup failed")

    return invariant(name, predicate)


class TestStepComposition(unittest.TestCase):
    def test_all_of_passes_and_names_every_failure(self):
        contract = all_of(flag("paid"), flag("packed"), flag("labelled"))
        self.assertIsNone(
            contract.check({"paid": True, "packed": True, "labelled": True})
        )
        violation = contract.check(
            {"paid": True, "packed": False, "labelled": False}
        )
        self.assertIn("2 of 3 contracts failed", violation.message)
        self.assertIn("packed: packed is not set", violation.message)
        self.assertIn("labelled: labelled is not set", violation.message)

    def test_any_of_second_alternative_passes(self):
        contract = any_of(flag("approved"), flag("override"))
        self.assertIsNone(contract.check({"approved": False, "override": True}))
        violation = contract.check({"approved": False, "override": False})
        self.assertIn("none of 2 alternatives passed", violation.message)
        self.assertIn("approved: approved is not set", violation.message)
        self.assertIn("override: override is not set", violation.message)

    def test_none_of_forbids_passing_child(self):
        contract = none_of(flag("deleted"), flag("purged"))
        self.assertIsNone(contract.check({"deleted": False, "purged": False}))
        violation = contract.check({"deleted": True, "purged": True})
        self.assertIn("forbidden contract passed: deleted, purged", violation.message)

    def test_at_least_quorum(self):
        contract = at_least(2, flag("identity"), flag("standing"), flag("no_dispute"))
        self.assertIsNone(
            contract.check(
                {"identity": True, "standing": True, "no_dispute": False}
            )
        )
        violation = contract.check(
            {"identity": True, "standing": False, "no_dispute": False}
        )
        self.assertIn("only 1 of 3 contracts passed, need at least 2", violation.message)

    def test_at_least_bounds_match_all_and_any(self):
        state = {"a": True, "b": False}
        self.assertIsNotNone(at_least(2, flag("a"), flag("b")).check(state))
        self.assertIsNone(at_least(1, flag("a"), flag("b")).check(state))

    def test_exactly_one_zero_and_two(self):
        contract = exactly_one(flag("card"), flag("wallet"))
        self.assertIsNone(contract.check({"card": True, "wallet": False}))
        none = contract.check({"card": False, "wallet": False})
        self.assertIn("exactly one contract must pass, none did", none.message)
        both = contract.check({"card": True, "wallet": True})
        self.assertIn("exactly one contract must pass, 2 did: card, wallet", both.message)

    def test_implies_guard_holds(self):
        contract = implies(flag("shipped"), flag("paid"))
        self.assertIsNone(contract.check({"shipped": True, "paid": True}))
        violation = contract.check({"shipped": True, "paid": False})
        self.assertIn(
            "guard shipped passed but requirement paid failed", violation.message
        )

    def test_implies_vacuous_when_guard_fails(self):
        contract = implies(flag("shipped"), flag("paid"))
        self.assertIsNone(contract.check({"shipped": False, "paid": False}))

    def test_list_form_and_custom_name(self):
        contract = any_of([flag("approved"), flag("override")], name="refund_path")
        self.assertEqual(contract.name, "refund_path")
        self.assertIsInstance(contract, CompositeContract)
        self.assertEqual(contract.phase, "invariant")
        self.assertEqual([c.name for c in contract.children], ["approved", "override"])

    def test_auto_names(self):
        self.assertEqual(all_of(flag("a"), flag("b")).name, "all_of(a,b)")
        self.assertEqual(
            at_least(2, flag("a"), flag("b"), flag("c")).name, "at_least(2,a,b,c)"
        )
        self.assertEqual(implies(flag("a"), flag("b")).name, "implies(a,b)")

    def test_nested_composition(self):
        contract = any_of(all_of(flag("paid"), flag("packed")), flag("override"))
        self.assertIsNone(
            contract.check({"paid": True, "packed": True, "override": False})
        )
        self.assertIsNone(
            contract.check({"paid": False, "packed": False, "override": True})
        )
        violation = contract.check(
            {"paid": True, "packed": False, "override": False}
        )
        self.assertIn("all_of(paid,packed): 1 of 2 contracts failed", violation.message)

    def test_post_phase_children_grade_transition(self):
        receipt = post(
            "receipt",
            lambda before, after: bool(after.get("receipt_id"))
            or "no receipt",
        )
        waiver = post(
            "waiver",
            lambda before, after: bool(after.get("waived")) or "not waived",
        )
        contract = any_of(receipt, waiver)
        self.assertEqual(contract.phase, "post")
        self.assertIsNone(
            contract.check({"waived": True}, before={"waived": False})
        )
        self.assertIsNotNone(
            contract.check({"waived": False}, before={"waived": False})
        )

    def test_pre_phase_children(self):
        contract = any_of(
            pre("approved", lambda s: bool(s.get("approved")) or "not approved"),
            pre("override", lambda s: bool(s.get("override")) or "no override"),
        )
        self.assertEqual(contract.phase, "pre")
        self.assertIsNone(contract.check({"approved": False, "override": True}))

    def test_every_child_evaluated_no_short_circuit(self):
        calls = []

        def counted(name, outcome):
            def predicate(state):
                calls.append(name)
                return outcome

            return invariant(name, predicate)

        contract = any_of(counted("first", True), counted("second", True))
        self.assertIsNone(contract.check({}))
        self.assertEqual(calls, ["first", "second"])


class TestRaisedPredicates(unittest.TestCase):
    def test_raised_child_fails_all_of(self):
        violation = all_of(flag("paid"), broken()).check({"paid": True})
        self.assertIn("broken: predicate raised RuntimeError", violation.message)

    def test_raised_alternative_does_not_block_verified_one(self):
        contract = any_of(broken(), flag("override"))
        self.assertIsNone(contract.check({"override": True}))

    def test_none_of_fails_when_predicate_raises(self):
        violation = none_of(broken()).check({})
        self.assertIn("cannot prove no forbidden contract passed", violation.message)

    def test_exactly_one_fails_when_predicate_raises(self):
        contract = exactly_one(flag("card"), broken())
        violation = contract.check({"card": True})
        self.assertIn("cannot prove exactly one contract passed", violation.message)

    def test_broken_guard_waives_nothing(self):
        contract = implies(broken("shipped_guard"), flag("paid"))
        violation = contract.check({"paid": False})
        self.assertIn("requirement paid is not waived", violation.message)

    def test_raised_requirement_fails(self):
        contract = implies(flag("shipped"), broken("paid_check"))
        violation = contract.check({"shipped": True})
        self.assertIn("requirement paid_check failed", violation.message)
        self.assertIn("predicate raised RuntimeError", violation.message)


class TestValidation(unittest.TestCase):
    def test_empty_children_rejected(self):
        for factory in (all_of, any_of, none_of, exactly_one):
            with self.assertRaises(ValueError):
                factory()
            with self.assertRaises(ValueError):
                factory([])

    def test_mixed_phases_rejected(self):
        with self.assertRaises(ValueError):
            all_of(flag("paid"), post("receipt", lambda b, a: True))

    def test_mixed_step_and_trajectory_rejected(self):
        with self.assertRaises(TypeError):
            any_of(flag("paid"), tool_before("pay", "ship"))

    def test_non_contract_rejected(self):
        with self.assertRaises(TypeError):
            all_of(flag("paid"), "packed")

    def test_at_least_k_bounds(self):
        with self.assertRaises(ValueError):
            at_least(0, flag("a"))
        with self.assertRaises(ValueError):
            at_least(3, flag("a"), flag("b"))
        with self.assertRaises(ValueError):
            at_least(True, flag("a"), flag("b"))

    def test_empty_name_and_bad_severity_rejected(self):
        with self.assertRaises(ValueError):
            all_of(flag("a"), name="")
        with self.assertRaises(ValueError):
            all_of(flag("a"), severity="block")


class TestTrajectoryComposition(unittest.TestCase):
    def test_any_of_orderings(self):
        contract = any_of(
            tool_before("pay", "ship"), tool_before("approve", "ship")
        )
        self.assertIsInstance(contract, CompositeTrajectoryContract)
        self.assertIsNone(
            contract.check([{"tool": "approve"}, {"tool": "ship"}])
        )
        violation = contract.check([{"tool": "ship"}])
        self.assertEqual(violation.phase, "trajectory")
        self.assertIn("none of 2 alternatives passed", violation.message)

    def test_implies_over_trajectory(self):
        contract = implies(
            tool_before("charge", "receipt"),
            tool_before("charge", "refund"),
        )
        # Guard fails when receipt runs before charge, so the
        # requirement is vacuous even though refund also ran early.
        records = [{"tool": "receipt"}, {"tool": "refund"}, {"tool": "charge"}]
        self.assertIsNone(contract.check(records))


class TestExplain(unittest.TestCase):
    def test_explain_tree(self):
        contract = any_of(all_of(flag("paid"), flag("packed")), flag("override"))
        tree = contract.explain(
            {"paid": True, "packed": False, "override": False}
        )
        self.assertEqual(tree["kind"], "any_of")
        self.assertFalse(tree["passed"])
        self.assertEqual(tree["children"][0]["kind"], "all_of")
        self.assertFalse(tree["children"][0]["passed"])
        self.assertEqual(
            [c["passed"] for c in tree["children"][0]["children"]], [True, False]
        )
        self.assertEqual(tree["children"][1]["kind"], "invariant")
        self.assertIn("override is not set", tree["children"][1]["message"])

    def test_explain_trajectory(self):
        contract = any_of(
            tool_before("pay", "ship"), tool_before("approve", "ship")
        )
        tree = contract.explain([{"tool": "approve"}, {"tool": "ship"}])
        self.assertTrue(tree["passed"])
        self.assertEqual(
            [c["passed"] for c in tree["children"]], [False, True]
        )


class TestRunnerIntegration(unittest.TestCase):
    def refund_contract(self, **kw):
        def approved(state):
            return (
                not state.get("refunded")
                or bool(state.get("approved"))
                or "refunded without approval"
            )

        def override(state):
            return (
                not state.get("refunded")
                or bool(state.get("override"))
                or "refunded without override"
            )

        return any_of(
            invariant("approved_path", approved),
            invariant("override_path", override),
            name="refund_path",
            **kw,
        )

    def test_override_path_stands(self):
        def agent(state, i):
            state["refunded"] = True
            return StepOutcome(state, tool="refund", done=True)

        config = LoopConfig(contracts=[self.refund_contract()])
        result = LoopRunner(config).run(
            agent, {"approved": False, "override": True, "refunded": False}
        )
        self.assertEqual(result.status, "completed")
        self.assertTrue(result.final_state["refunded"])

    def test_neither_path_rolls_back(self):
        def agent(state, i):
            state["refunded"] = True
            return StepOutcome(state, tool="refund", done=True)

        config = LoopConfig(contracts=[self.refund_contract()])
        result = LoopRunner(config).run(
            agent, {"approved": False, "override": False, "refunded": False}
        )
        self.assertEqual(result.status, "violation")
        self.assertFalse(result.final_state["refunded"])
        self.assertTrue(result.rollback_verified)

    def test_warn_composite_records_but_does_not_block(self):
        def agent(state, i):
            state["refunded"] = True
            return StepOutcome(state, tool="refund", done=True)

        config = LoopConfig(contracts=[self.refund_contract(severity="warn")])
        result = LoopRunner(config).run(
            agent, {"approved": False, "override": False, "refunded": False}
        )
        self.assertEqual(result.status, "completed")
        self.assertTrue(result.final_state["refunded"])

    def test_warn_child_still_counts_inside_error_composite(self):
        contract = all_of(flag("paid"), flag("packed", severity="warn"))
        violation = contract.check({"paid": True, "packed": False})
        self.assertIsNotNone(violation)
        self.assertEqual(violation.severity, "error")

    def test_coverage_sees_composite_as_one_contract(self):
        def agent(state, i):
            state["refunded"] = True
            return StepOutcome(state, tool="refund", done=True)

        contract = self.refund_contract()
        result = LoopRunner(LoopConfig(contracts=[contract])).run(
            agent, {"approved": False, "override": False, "refunded": False}
        )
        report = contract_coverage([contract], [result])
        self.assertEqual(report.entries[0].name, "refund_path")
        self.assertEqual(report.entries[0].status, "violated")


class TestSeededCases(unittest.TestCase):
    def test_seeded_cases_detect_all_planted(self):
        result = evaluate_composition()
        self.assertEqual(result["planted_total"], 8)
        self.assertEqual(result["planted_detected"], 8)
        self.assertEqual(result["clean_total"], 8)
        self.assertEqual(result["clean_false_positives"], 0)

    def test_seeded_cases_shape(self):
        cases = seeded_composition_cases()
        self.assertEqual(len(cases), 16)
        self.assertEqual(sum(1 for c in cases if c["planted"]), 8)


if __name__ == "__main__":
    unittest.main()
