import unittest

from agent_loop_contracts import (
    SpeculativeLedger,
    SpeculativePolicy,
    check_speculative,
    evaluate_speculative,
    seeded_speculative_cases,
    speculative_contract,
)


def policy(**overrides):
    kwargs = {
        "max_draft_tokens": 5,
        "draft_version": "draft-v2",
        "target_version": "target-v7",
        "temperature": 0.0,
        "top_p": 1.0,
        "vocab_size": 1000,
        "eos_token": 2,
    }
    kwargs.update(overrides)
    return SpeculativePolicy(**kwargs)


def verify(gate, **overrides):
    kwargs = {
        "round_id": "round-1",
        "at": 0,
        "sequence_id": "seq-1",
        "draft_tokens": [11, 12, 13, 14],
        "accepted_count": 2,
        "emitted_tokens": [11, 12, 99],
        "kv_length_before": 40,
        "kv_retained_length": 42,
        "kv_rolled_back": 2,
        "draft_version": "draft-v2",
        "target_version": "target-v7",
        "temperature": 0.0,
        "top_p": 1.0,
    }
    kwargs.update(overrides)
    return gate.verify_round(**kwargs)


def kinds(decision):
    return [f.kind for f in decision.findings]


class PolicyTests(unittest.TestCase):
    def test_policy_round_trip(self):
        pol = policy(min_acceptance_rate=0.4)
        self.assertEqual(
            SpeculativePolicy.from_dict(pol.to_dict()), pol)

    def test_policy_fingerprint_checked(self):
        data = policy().to_dict()
        data["max_draft_tokens"] = 9
        with self.assertRaises(ValueError):
            SpeculativePolicy.from_dict(data)

    def test_policy_unknown_field_rejected(self):
        data = policy().to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            SpeculativePolicy.from_dict(data)

    def test_policy_needs_max_draft_tokens(self):
        with self.assertRaises(ValueError):
            SpeculativePolicy.from_dict({})

    def test_policy_validation(self):
        for kwargs in (
                {"max_draft_tokens": 0},
                {"max_draft_tokens": 5, "temperature": -1},
                {"max_draft_tokens": 5, "top_p": 0},
                {"max_draft_tokens": 5, "top_p": 1.5},
                {"max_draft_tokens": 5, "vocab_size": 0},
                {"max_draft_tokens": 5, "vocab_size": 10,
                 "eos_token": 10},
                {"max_draft_tokens": 5,
                 "min_acceptance_rate": 2},
                {"max_draft_tokens": 5, "draft_version": ""}):
            with self.assertRaises(ValueError, msg=repr(kwargs)):
                SpeculativePolicy(**kwargs)


class RoundTests(unittest.TestCase):
    def test_faithful_round_accepted_with_measured_rates(self):
        gate = SpeculativeLedger(policy())
        decision = verify(
            gate, claimed_acceptance_rate=0.5,
            claimed_tokens_per_target_forward=3.0)
        self.assertTrue(decision.allowed, decision.message)
        self.assertEqual(decision.acceptance_rate, 0.5)
        self.assertEqual(
            decision.tokens_per_target_forward, 3.0)
        self.assertEqual(decision.kv_retained_length, 42)
        self.assertEqual(decision.total_proposed, 4)
        self.assertEqual(decision.total_accepted, 2)
        self.assertEqual(decision.total_emitted, 3)
        self.assertEqual(
            decision.cumulative_acceptance_rate, 0.5)

    def test_full_accept_emits_bonus(self):
        decision = verify(
            SpeculativeLedger(policy()), accepted_count=4,
            emitted_tokens=[11, 12, 13, 14, 99],
            kv_retained_length=44, kv_rolled_back=0)
        self.assertTrue(decision.allowed, decision.message)
        self.assertEqual(decision.acceptance_rate, 1.0)

    def test_empty_draft_emits_plain_token(self):
        decision = verify(
            SpeculativeLedger(policy()), draft_tokens=[],
            accepted_count=0, emitted_tokens=[99],
            kv_retained_length=40, kv_rolled_back=0)
        self.assertTrue(decision.allowed, decision.message)
        self.assertIsNone(decision.acceptance_rate)

    def test_draft_length_exceeded(self):
        decision = verify(
            SpeculativeLedger(policy()),
            draft_tokens=[11, 12, 13, 14, 15, 16],
            accepted_count=6,
            emitted_tokens=[11, 12, 13, 14, 15, 16, 99],
            kv_retained_length=46, kv_rolled_back=0)
        self.assertIn("draft_length_exceeded", kinds(decision))

    def test_accepted_exceeds_draft(self):
        decision = verify(
            SpeculativeLedger(policy()), accepted_count=5)
        self.assertIn("accepted_exceeds_draft", kinds(decision))

    def test_emitted_prefix_mismatch(self):
        decision = verify(
            SpeculativeLedger(policy()),
            emitted_tokens=[11, 77, 99])
        self.assertIn(
            "emitted_prefix_mismatch", kinds(decision))

    def test_tokens_after_rejection(self):
        decision = verify(
            SpeculativeLedger(policy()),
            emitted_tokens=[11, 12, 99, 14])
        self.assertIn("tokens_after_rejection", kinds(decision))

    def test_missing_correction(self):
        decision = verify(
            SpeculativeLedger(policy()),
            emitted_tokens=[11, 12])
        self.assertIn(
            "missing_correction_or_bonus", kinds(decision))

    def test_greedy_correction_cannot_repeat_rejected(self):
        decision = verify(
            SpeculativeLedger(policy()),
            emitted_tokens=[11, 12, 13])
        self.assertIn(
            "greedy_correction_equals_rejected",
            kinds(decision))

    def test_sampling_correction_may_repeat_rejected(self):
        gate = SpeculativeLedger(policy(temperature=0.7))
        decision = verify(
            gate, emitted_tokens=[11, 12, 13],
            temperature=0.7)
        self.assertTrue(decision.allowed, decision.message)

    def test_kv_retained_mismatch(self):
        decision = verify(
            SpeculativeLedger(policy()), kv_retained_length=44)
        self.assertIn("kv_retained_mismatch", kinds(decision))

    def test_kv_rollback_mismatch(self):
        decision = verify(
            SpeculativeLedger(policy()), kv_rolled_back=1)
        self.assertIn("kv_rollback_mismatch", kinds(decision))

    def test_kv_continuity_across_rounds(self):
        gate = SpeculativeLedger(policy())
        self.assertTrue(verify(gate).allowed)
        decision = verify(
            gate, round_id="round-2", at=1,
            kv_length_before=45, kv_retained_length=47)
        self.assertIn(
            "kv_continuity_mismatch", kinds(decision))
        decision = verify(
            gate, round_id="round-3", at=2,
            kv_length_before=43, kv_retained_length=45)
        self.assertTrue(decision.allowed, decision.message)

    def test_version_pins(self):
        decision = verify(
            SpeculativeLedger(policy()),
            draft_version="draft-v3")
        self.assertIn("draft_version_mismatch", kinds(decision))
        decision = verify(
            SpeculativeLedger(policy()),
            target_version="target-v8")
        self.assertIn(
            "target_version_mismatch", kinds(decision))

    def test_sampling_pins(self):
        decision = verify(
            SpeculativeLedger(policy()), temperature=0.7)
        self.assertIn("temperature_mismatch", kinds(decision))
        decision = verify(
            SpeculativeLedger(policy()), top_p=0.9)
        self.assertIn("top_p_mismatch", kinds(decision))

    def test_claimed_rates_recomputed(self):
        decision = verify(
            SpeculativeLedger(policy()),
            claimed_acceptance_rate=0.9)
        self.assertIn(
            "claimed_acceptance_rate_mismatch",
            kinds(decision))
        decision = verify(
            SpeculativeLedger(policy()),
            claimed_tokens_per_target_forward=5.0)
        self.assertIn(
            "claimed_tokens_per_forward_mismatch",
            kinds(decision))

    def test_token_bounds(self):
        decision = verify(
            SpeculativeLedger(policy()),
            emitted_tokens=[11, 12, 1000])
        self.assertIn("token_out_of_vocab", kinds(decision))
        decision = verify(
            SpeculativeLedger(policy()),
            emitted_tokens=[11, 12, -1])
        self.assertIn("invalid_token", kinds(decision))
        decision = verify(
            SpeculativeLedger(policy()),
            emitted_tokens=[11, 12, True])
        self.assertIn("invalid_token", kinds(decision))

    def test_eos_rules(self):
        decision = verify(
            SpeculativeLedger(policy()),
            draft_tokens=[11, 2], accepted_count=2,
            emitted_tokens=[11, 2], finished=True,
            kv_retained_length=42, kv_rolled_back=0)
        self.assertTrue(decision.allowed, decision.message)
        decision = verify(
            SpeculativeLedger(policy()),
            emitted_tokens=[11, 12, 2])
        self.assertIn("eos_without_finish", kinds(decision))

    def test_round_after_finish_refused(self):
        gate = SpeculativeLedger(policy())
        self.assertTrue(verify(
            gate, draft_tokens=[11, 2], accepted_count=2,
            emitted_tokens=[11, 2], finished=True,
            kv_retained_length=42, kv_rolled_back=0).allowed)
        decision = verify(
            gate, round_id="round-2", at=1,
            kv_length_before=42, kv_retained_length=44)
        self.assertIn("sequence_finished", kinds(decision))

    def test_duplicate_round_refused(self):
        gate = SpeculativeLedger(policy())
        self.assertTrue(verify(gate).allowed)
        decision = verify(
            gate, at=1, kv_length_before=43,
            kv_retained_length=45)
        self.assertIn("duplicate_round_id", kinds(decision))

    def test_step_regression_refused(self):
        gate = SpeculativeLedger(policy())
        self.assertTrue(verify(gate, at=5).allowed)
        decision = verify(
            gate, round_id="round-2", at=4,
            kv_length_before=43, kv_retained_length=45)
        self.assertIn("step_regression", kinds(decision))

    def test_refusal_mutates_no_totals(self):
        gate = SpeculativeLedger(policy())
        decision = verify(gate, kv_retained_length=44)
        self.assertFalse(decision.allowed)
        self.assertEqual(gate.total_proposed, 0)
        self.assertEqual(gate.checked, 1)
        self.assertEqual(gate.rejected_rounds, 1)
        self.assertTrue(verify(
            gate, round_id="round-2", at=1).allowed)

    def test_audit_mutates_nothing(self):
        gate = SpeculativeLedger(policy())
        decision = gate.audit_round(
            "round-1", 0, "seq-1", [11, 12, 13, 14], 2,
            [11, 12, 99], 40, kv_retained_length=42,
            kv_rolled_back=2, draft_version="draft-v2",
            target_version="target-v7", temperature=0.0,
            top_p=1.0)
        self.assertTrue(decision.allowed, decision.message)
        self.assertEqual(gate.checked, 0)
        self.assertEqual(gate.total_proposed, 0)
        self.assertTrue(verify(gate).allowed)

    def test_acceptance_floor(self):
        gate = SpeculativeLedger(policy(
            min_acceptance_rate=0.5,
            min_draft_tokens_for_rate=5))
        decision = verify(
            gate, draft_tokens=[11, 12, 13, 14, 15],
            accepted_count=1, emitted_tokens=[11, 99],
            kv_retained_length=41, kv_rolled_back=4)
        self.assertIn(
            "acceptance_rate_below_floor", kinds(decision))

    def test_floor_not_judged_before_evidence(self):
        gate = SpeculativeLedger(policy(
            min_acceptance_rate=0.9,
            min_draft_tokens_for_rate=20))
        self.assertTrue(verify(gate).allowed)

    def test_undeclared_pins_not_judged(self):
        gate = SpeculativeLedger(
            SpeculativePolicy(max_draft_tokens=5))
        decision = verify(
            gate, draft_version="anything",
            target_version="else", temperature=0.7,
            top_p=0.9)
        self.assertTrue(decision.allowed, decision.message)

    def test_decision_serialises(self):
        decision = verify(SpeculativeLedger(policy()))
        data = decision.to_dict()
        self.assertTrue(data["allowed"])
        self.assertEqual(data["acceptance_rate"], 0.5)


class GradingTests(unittest.TestCase):
    def test_seeded_cases(self):
        result = evaluate_speculative()
        self.assertEqual(result["caught"], 20)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 8)
        for case in seeded_speculative_cases():
            report = check_speculative(
                case["records"], case["policy"])
            if case["planted"]:
                self.assertFalse(report.ok, case["name"])
                self.assertIn(case["kind"], report.kinds(),
                              case["name"])
            else:
                self.assertTrue(report.ok, case["name"])

    def test_action_records_and_nesting(self):
        records = [
            {"tool": "decode", "args": {
                "action": "round",
                "speculative": {
                    "round_id": "round-1", "at": 0,
                    "sequence_id": "seq-1",
                    "draft_tokens": [11, 12, 13, 14],
                    "accepted_count": 2,
                    "emitted_tokens": [11, 12, 99, 14],
                    "kv_length_before": 40,
                    "kv_retained_length": 42,
                    "kv_rolled_back": 2,
                    "draft_version": "draft-v2",
                    "target_version": "target-v7",
                    "temperature": 0.0, "top_p": 1.0}}},
        ]
        report = check_speculative(records, policy())
        self.assertFalse(report.ok)
        self.assertIn("tokens_after_rejection", report.kinds())
        self.assertEqual(report.rounds_rejected, 1)
        self.assertIn("verdict: violation", report.summary())

    def test_report_totals(self):
        clean = seeded_speculative_cases()[20]
        report = check_speculative(
            clean["records"], clean["policy"])
        self.assertTrue(report.ok)
        self.assertEqual(report.total_proposed, 4)
        self.assertEqual(report.total_accepted, 2)
        self.assertEqual(
            report.cumulative_acceptance_rate, 0.5)
        self.assertTrue(report.to_dict()["ok"])

    def test_contract_packages_grading(self):
        contract = speculative_contract(policy())
        clean = seeded_speculative_cases()[20]
        self.assertTrue(
            contract.predicate(clean["records"]) is True)
        planted = seeded_speculative_cases()[3]
        verdict = contract.predicate(planted["records"])
        self.assertIn("tokens_after_rejection", verdict)

    def test_invalid_record_reported(self):
        records = [{"tool": "speculative_round",
                    "args": {"round_id": "round-1"}}]
        report = check_speculative(records, policy())
        self.assertFalse(report.ok)
        self.assertTrue(report.kinds())


if __name__ == "__main__":
    unittest.main()
