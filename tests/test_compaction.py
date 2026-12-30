import unittest

from agent_loop_contracts import (
    CarriedFact,
    CompactionLedger,
    CompactionPolicy,
    check_compaction,
    compaction_contract,
    evaluate_compaction,
    seeded_compaction_cases,
)


def ledger(policy=None):
    gate = CompactionLedger(
        policy or CompactionPolicy(max_summary_ratio=0.5))
    gate.declare_fact("c1", 0, "constraint", "refund-approval",
                      "manager approval", polarity="negated",
                      source="user")
    gate.declare_fact("id1", 1, "identifier", "order",
                      "ORD-1042", source="tool:lookup")
    gate.declare_fact("u1", 2, "unresolved", "address-check",
                      "verify postcode", source="user")
    gate.declare_fact("v1", 3, "value", "budget", "100",
                      source="user")
    gate.declare_fact("v2", 4, "value", "budget", "150",
                      source="user")
    return gate


def faithful():
    return [
        {"fact_id": "c1", "value": "manager approval",
         "polarity": "negated", "source": "user"},
        {"fact_id": "id1", "value": "ORD-1042",
         "source": "tool:lookup"},
        {"fact_id": "u1", "value": "verify postcode",
         "source": "user"},
        {"fact_id": "v2", "value": "150", "source": "user",
         "version": 2},
    ]


class PolicyTests(unittest.TestCase):
    def test_ratio_required_and_bounded(self):
        with self.assertRaises(ValueError):
            CompactionPolicy(max_summary_ratio=0)
        with self.assertRaises(ValueError):
            CompactionPolicy(max_summary_ratio=1.5)
        with self.assertRaises(ValueError):
            CompactionPolicy(max_summary_ratio=True)

    def test_unknown_pinned_kind_refused(self):
        with self.assertRaises(ValueError):
            CompactionPolicy(max_summary_ratio=0.5,
                             pinned_kinds=("mood",))

    def test_policy_round_trip_and_fingerprint(self):
        policy = CompactionPolicy(
            max_summary_ratio=0.4,
            pinned_kinds=("constraint", "identifier"))
        restored = CompactionPolicy.from_dict(policy.to_dict())
        self.assertEqual(restored, policy)
        tampered = policy.to_dict()
        tampered["max_summary_ratio"] = 0.9
        with self.assertRaises(ValueError):
            CompactionPolicy.from_dict(tampered)
        with self.assertRaises(ValueError):
            CompactionPolicy.from_dict(
                {"max_summary_ratio": 0.5, "surprise": 1})


class LedgerTests(unittest.TestCase):
    def test_faithful_compaction_accepted(self):
        gate = ledger()
        decision = gate.propose_compaction(
            "cmp-1", 10, 2000, 400, faithful(),
            claimed_preserved=4, claimed_dropped=0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.preserved, 4)
        self.assertEqual(decision.ratio, 0.2)

    def test_dropped_constraint_refused_and_nothing_retires(self):
        gate = ledger()
        decision = gate.propose_compaction(
            "cmp-1", 10, 2000, 400, faithful()[1:])
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "dropped_pinned_fact")
        self.assertEqual(len(gate.pinned_facts), 4)
        retry = gate.propose_compaction(
            "cmp-2", 11, 2000, 400, faithful())
        self.assertTrue(retry.allowed)

    def test_flipped_polarity_refused(self):
        carried = faithful()
        carried[0] = dict(carried[0], polarity="affirmed")
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertEqual(decision.kind, "polarity_flipped")

    def test_altered_identifier_refused(self):
        carried = faithful()
        carried[1] = dict(carried[1], value="ORD-1043")
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertEqual(decision.kind, "identifier_altered")

    def test_stale_value_by_version_and_by_value(self):
        carried = faithful()
        carried[3] = dict(carried[3], value="100", version=1)
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertEqual(decision.kind, "stale_value")
        carried = faithful()
        carried[3] = dict(carried[3], value="100", version=None)
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertEqual(decision.kind, "stale_value")

    def test_superseded_fact_carried_refused(self):
        carried = faithful() + [
            {"fact_id": "v1", "value": "100", "source": "user"}]
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertEqual(decision.kind, "stale_value")

    def test_invented_fact_refused_unless_allowed(self):
        carried = faithful() + [
            {"fact_id": "c9", "value": "free shipping",
             "source": "summary"}]
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertEqual(decision.kind, "invented_fact")
        self.assertEqual(decision.invented, 1)
        gate = ledger(CompactionPolicy(max_summary_ratio=0.5,
                                       allow_invented=True))
        decision = gate.propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.invented, 1)

    def test_unresolved_closed_without_resolution_refused(self):
        carried = faithful()
        carried[2] = dict(carried[2], status="resolved")
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertEqual(decision.kind, "unresolved_closed")

    def test_resolved_fact_may_drop_and_not_reopen(self):
        gate = ledger()
        self.assertTrue(gate.resolve_fact(
            "u1", 5, "postcode verified").allowed)
        carried = [c for c in faithful()
                   if c["fact_id"] != "u1"]
        self.assertTrue(gate.propose_compaction(
            "cmp-1", 10, 2000, 400, carried).allowed)
        gate = ledger()
        gate.resolve_fact("u1", 5, "postcode verified")
        decision = gate.propose_compaction(
            "cmp-1", 10, 2000, 400, faithful())
        self.assertEqual(decision.kind, "unresolved_reopened")

    def test_provenance_required_by_default(self):
        carried = faithful()
        carried[1] = dict(carried[1], source=None)
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertEqual(decision.kind, "provenance_lost")
        gate = ledger(CompactionPolicy(
            max_summary_ratio=0.5, require_provenance=False))
        self.assertTrue(gate.propose_compaction(
            "cmp-1", 10, 2000, 400, carried).allowed)

    def test_summary_ratio_bound_inclusive(self):
        gate = ledger()
        self.assertTrue(gate.propose_compaction(
            "cmp-1", 10, 2000, 1000, faithful()).allowed)
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 1001, faithful())
        self.assertEqual(decision.kind, "summary_too_large")

    def test_claimed_stats_checked(self):
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, faithful(),
            claimed_preserved=5)
        self.assertEqual(decision.kind, "claimed_stats_mismatch")

    def test_conflicting_and_duplicate_carry_refused(self):
        carried = faithful() + [
            {"fact_id": "v2", "value": "200", "source": "user"}]
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertEqual(decision.kind,
                         "conflicting_carried_fact")
        carried = faithful() + [faithful()[3]]
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertEqual(decision.kind, "duplicate_carried_fact")

    def test_unpinned_kind_retires_and_cannot_return(self):
        policy = CompactionPolicy(
            max_summary_ratio=0.5,
            pinned_kinds=("constraint", "identifier",
                          "unresolved"))
        gate = ledger(policy)
        decision = gate.propose_compaction(
            "cmp-1", 10, 2000, 400, faithful()[:3])
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.dropped, 1)
        decision = gate.propose_compaction(
            "cmp-2", 20, 400, 200, faithful())
        self.assertEqual(decision.kind, "retired_fact_carried")

    def test_second_compaction_checked_against_survivors(self):
        gate = ledger()
        gate.propose_compaction("cmp-1", 10, 2000, 400,
                                faithful())
        decision = gate.propose_compaction(
            "cmp-2", 20, 400, 200, faithful()[1:])
        self.assertEqual(decision.kind, "dropped_pinned_fact")

    def test_audit_mutates_nothing(self):
        gate = ledger()
        decision = gate.audit_compaction(
            "cmp-1", 10, 2000, 400, faithful()[1:])
        self.assertFalse(decision.allowed)
        self.assertEqual(gate.checked, 0)
        self.assertTrue(gate.propose_compaction(
            "cmp-1", 10, 2000, 400, faithful()).allowed)

    def test_step_clock_only_moves_forward(self):
        gate = ledger()
        decision = gate.propose_compaction(
            "cmp-1", 2, 2000, 400, faithful())
        self.assertEqual(decision.kind, "step_regression")

    def test_duplicate_ids_refused(self):
        gate = ledger()
        decision = gate.declare_fact(
            "c1", 5, "constraint", "other", "x")
        self.assertEqual(decision.kind, "duplicate_fact_id")
        gate.propose_compaction("cmp-1", 10, 2000, 400,
                                faithful())
        decision = gate.propose_compaction(
            "cmp-1", 11, 400, 200, faithful())
        self.assertEqual(decision.kind,
                         "duplicate_compaction_id")

    def test_declare_validation(self):
        gate = CompactionLedger(
            CompactionPolicy(max_summary_ratio=0.5))
        with self.assertRaises(ValueError):
            gate.declare_fact("x", 0, "identifier", "order",
                              "ORD-1", polarity="negated")
        with self.assertRaises(ValueError):
            gate.declare_fact("x", 0, "mood", "k", "v")
        with self.assertRaises(ValueError):
            gate.resolve_fact("x", 0, "")

    def test_resolve_unknown_or_wrong_kind(self):
        gate = ledger()
        self.assertEqual(
            gate.resolve_fact("nope", 5, "done").kind,
            "unknown_fact")
        self.assertEqual(
            gate.resolve_fact("c1", 5, "done").kind,
            "fact_not_unresolved")

    def test_carried_fact_objects_accepted(self):
        carried = [CarriedFact(**c) for c in faithful()]
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertTrue(decision.allowed)

    def test_faithful_paraphrase_refused_exact_value_limit(self):
        # Honest limit: values compare exactly, so a faithful
        # paraphrase of a declared value is refused. Declared
        # values must be canonical before compaction.
        carried = faithful()
        carried[3] = dict(carried[3], value="one hundred fifty")
        decision = ledger().propose_compaction(
            "cmp-1", 10, 2000, 400, carried)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "value_altered")


class TraceTests(unittest.TestCase):
    def test_check_compaction_grades_records(self):
        records = [
            {"tool": "declare_fact", "args": {
                "fact_id": "c1", "at": 0, "kind": "constraint",
                "key": "refund-approval",
                "value": "manager approval",
                "polarity": "negated", "source": "user"}},
            {"tool": "propose_compaction", "args": {
                "compaction_id": "cmp-1", "at": 5,
                "source_chars": 2000, "summary_chars": 400,
                "carried": []}},
            {"tool": "unrelated", "args": {}},
        ]
        report = check_compaction(
            records, CompactionPolicy(max_summary_ratio=0.5))
        self.assertFalse(report.ok)
        self.assertEqual(report.kinds(), ["dropped_pinned_fact"])
        self.assertEqual(report.actions_checked, 2)

    def test_nested_action_records(self):
        records = [
            {"tool": "step", "args": {"compaction": {
                "action": "declare", "fact_id": "id1", "at": 0,
                "kind": "identifier", "key": "order",
                "value": "ORD-1042", "source": "tool:lookup"}}},
            {"tool": "step", "args": {"compaction": {
                "action": "compact", "compaction_id": "cmp-1",
                "at": 5, "source_chars": 1000,
                "summary_chars": 200,
                "carried": [{"fact_id": "id1",
                             "value": "ORD-1042",
                             "source": "tool:lookup"}]}}},
        ]
        report = check_compaction(
            records, CompactionPolicy(max_summary_ratio=0.5))
        self.assertTrue(report.ok, report.summary())

    def test_invalid_record_named_not_raised(self):
        records = [{"tool": "declare_fact", "args": {
            "fact_id": "x", "at": 0, "kind": "mood",
            "key": "k", "value": "v"}}]
        report = check_compaction(
            records, CompactionPolicy(max_summary_ratio=0.5))
        self.assertEqual(report.kinds(),
                         ["invalid_compaction_record"])

    def test_contract_packages_grading(self):
        contract = compaction_contract(
            CompactionPolicy(max_summary_ratio=0.5))
        records = [
            {"tool": "declare_fact", "args": {
                "fact_id": "c1", "at": 0, "kind": "constraint",
                "key": "k", "value": "v", "source": "user"}},
            {"tool": "propose_compaction", "args": {
                "compaction_id": "cmp-1", "at": 5,
                "source_chars": 1000, "summary_chars": 100,
                "carried": []}},
        ]
        violation = contract.check(records)
        self.assertIsNotNone(violation)
        self.assertIn("dropped_pinned_fact", violation.message)

    def test_seeded_cases_all_caught_no_false_positives(self):
        result = evaluate_compaction()
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["caught"], 14)
        self.assertEqual(result["clean"], 7)
        for case in seeded_compaction_cases():
            if case["planted"]:
                report = check_compaction(
                    case["records"], case["policy"])
                self.assertIn(case["kind"], report.kinds(),
                              case["name"])


if __name__ == "__main__":
    unittest.main()
