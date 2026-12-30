"""Tests for eval contamination contracts."""

import unittest

from agent_loop_contracts import (
    ContaminationLedger,
    ContaminationPolicy,
    check_contamination,
    contamination_contract,
    contamination_tokens,
    evaluate_contamination,
    seeded_contamination_cases,
)

EVAL = ("a train leaves the station at dawn and travels "
        "toward the river crossing near the old mill")
CLEAN = ("photosynthesis converts sunlight water and carbon "
         "dioxide into oxygen and stored chemical energy")
ANSWER = "forty two kilometres per hour"


def make_ledger(**policy_kwargs):
    policy_kwargs.setdefault("max_jaccard", 0.5)
    policy_kwargs.setdefault("max_containment", 0.8)
    policy_kwargs.setdefault("shingle_size", 3)
    ledger = ContaminationLedger(
        ContaminationPolicy(**policy_kwargs))
    return ledger


def stocked_ledger(**policy_kwargs):
    ledger = make_ledger(**policy_kwargs)
    decision = ledger.register_eval(
        "eval-1", 0, EVAL, answer=ANSWER)
    assert decision.allowed, decision.message
    decision = ledger.freeze_eval_suite(1, "suite-1")
    assert decision.allowed, decision.message
    return ledger


class PolicyTests(unittest.TestCase):
    def test_jaccard_bound_required_and_validated(self):
        with self.assertRaises(TypeError):
            ContaminationPolicy()
        for bad in (-0.1, 1.1, "0.5", True, float("nan")):
            with self.assertRaises(ValueError):
                ContaminationPolicy(max_jaccard=bad)

    def test_containment_and_shingle_validated(self):
        with self.assertRaises(ValueError):
            ContaminationPolicy(max_jaccard=0.5,
                                max_containment=2)
        for bad in (1, 33, 2.5, True):
            with self.assertRaises(ValueError):
                ContaminationPolicy(max_jaccard=0.5,
                                    shingle_size=bad)

    def test_switches_and_minimums_validated(self):
        with self.assertRaises(ValueError):
            ContaminationPolicy(max_jaccard=0.5,
                                check_answers="yes")
        with self.assertRaises(ValueError):
            ContaminationPolicy(max_jaccard=0.5,
                                min_answer_tokens=0)
        with self.assertRaises(ValueError):
            ContaminationPolicy(max_jaccard=0.5,
                                max_eval_overlap=1.5)
        with self.assertRaises(ValueError):
            ContaminationPolicy(max_jaccard=0.5,
                                require_source_group=1)
        with self.assertRaises(ValueError):
            ContaminationPolicy(max_jaccard=0.5,
                                min_eval_items=0)
        with self.assertRaises(ValueError):
            ContaminationPolicy(max_jaccard=0.5,
                                min_training_items=0)

    def test_serialisation_round_trip_and_fingerprint(self):
        policy = ContaminationPolicy(
            max_jaccard=0.4, max_containment=0.7,
            shingle_size=4, max_eval_overlap=0.6,
            require_source_group=True)
        data = policy.to_dict()
        self.assertEqual(
            ContaminationPolicy.from_dict(data), policy)
        tampered = dict(data, max_jaccard=0.9)
        with self.assertRaises(ValueError):
            ContaminationPolicy.from_dict(tampered)
        with self.assertRaises(ValueError):
            ContaminationPolicy.from_dict(
                dict(data, surprise=True))
        with self.assertRaises(ValueError):
            ContaminationPolicy.from_dict({"max_containment": 0.5})
        with self.assertRaises(ValueError):
            ContaminationPolicy.from_dict("not a dict")


class NormalisationTests(unittest.TestCase):
    def test_case_punctuation_and_spacing_fold(self):
        self.assertEqual(
            contamination_tokens("Hello,  WORLD!"),
            ("hello", "world"))

    def test_fullwidth_and_accents_fold(self):
        self.assertEqual(
            contamination_tokens("Ｈｅｌｌｏ café"),
            ("hello", "café"))

    def test_non_string_rejected(self):
        with self.assertRaises(ValueError):
            contamination_tokens(42)


class LedgerTests(unittest.TestCase):
    def test_clean_item_admitted_and_seals(self):
        ledger = stocked_ledger()
        decision = ledger.admit_training("train-1", 2, CLEAN)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kind, "training_admitted")
        self.assertEqual(decision.jaccard, 0.0)
        sealed = ledger.seal_dataset(
            3, claimed_checked=1, claimed_admitted=1,
            claimed_rejected=0, claimed_max_jaccard=0.0,
            claimed_max_containment=0.0)
        self.assertTrue(sealed.allowed, sealed.message)
        self.assertTrue(ledger.sealed)

    def test_exact_copy_refused_despite_loose_bounds(self):
        ledger = stocked_ledger(max_jaccard=1.0,
                                max_containment=1.0)
        decision = ledger.admit_training("train-1", 2, EVAL)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "exact_match")
        self.assertEqual(decision.matched_id, "eval-1")
        self.assertEqual(ledger.training_admitted, 0)
        self.assertEqual(ledger.training_rejected, 1)

    def test_punctuation_and_case_copy_is_exact(self):
        ledger = stocked_ledger()
        decision = ledger.admit_training(
            "train-1", 2,
            "A TRAIN leaves the station at dawn, and travels "
            "toward the river crossing near the old mill!")
        self.assertEqual(decision.kind, "exact_match")

    def test_near_duplicate_refused_with_metrics(self):
        ledger = stocked_ledger()
        decision = ledger.admit_training(
            "train-1", 2,
            "a train leaves the station at dawn and travels "
            "toward the river crossing near the new mill")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "near_duplicate")
        self.assertGreater(decision.jaccard, 0.5)
        self.assertGreater(decision.shared, 0)
        self.assertEqual(decision.matched_id, "eval-1")

    def test_embedded_eval_item_trips_containment_only(self):
        ledger = stocked_ledger()
        decision = ledger.admit_training(
            "train-1", 2, CLEAN + " " + EVAL + " " + CLEAN)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "containment_exceeded")
        self.assertLessEqual(decision.jaccard, 0.5)
        self.assertEqual(decision.containment, 1.0)

    def test_short_eval_item_uses_token_fallback(self):
        ledger = make_ledger(shingle_size=5)
        ledger.register_eval("eval-short", 0, "red fox jumps")
        ledger.freeze_eval_suite(1, "suite-1")
        decision = ledger.admit_training(
            "train-1", 2, "the red fox jumps over fences "
            "and hedges in the wide green field today")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.containment, 1.0)

    def test_short_training_excerpt_refused(self):
        ledger = stocked_ledger()
        decision = ledger.admit_training(
            "train-1", 2, "river crossing near the old")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.containment, 1.0)

    def test_shared_boilerplate_under_bounds_admitted(self):
        ledger = stocked_ledger()
        decision = ledger.admit_training(
            "train-1", 2,
            "a train leaves the station at dawn while "
            "passengers buy coffee and read newspapers "
            "on the platform benches")
        self.assertTrue(decision.allowed, decision.message)
        self.assertGreater(decision.jaccard, 0.0)
        self.assertLess(decision.jaccard, 0.5)

    def test_answer_leak_refused(self):
        ledger = stocked_ledger()
        decision = ledger.admit_training(
            "train-1", 2,
            "the worked solution ends with forty two "
            "kilometres per hour exactly")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "answer_leak")
        self.assertEqual(decision.matched_id, "eval-1")

    def test_short_answer_not_searched(self):
        ledger = make_ledger()
        ledger.register_eval("eval-1", 0, EVAL,
                             answer="forty two")
        ledger.freeze_eval_suite(1, "suite-1")
        decision = ledger.admit_training(
            "train-1", 2,
            "the result is forty two in total units for "
            "this worked example here")
        self.assertTrue(decision.allowed, decision.message)

    def test_answer_check_can_be_declared_off(self):
        ledger = stocked_ledger(check_answers=False)
        decision = ledger.admit_training(
            "train-1", 2,
            "the worked solution ends with forty two "
            "kilometres per hour exactly")
        self.assertTrue(decision.allowed, decision.message)

    def test_canary_leak_refused(self):
        ledger = make_ledger()
        self.assertTrue(ledger.register_canary(
            "canary alpha bravo charlie", 0).allowed)
        ledger.register_eval("eval-1", 1, EVAL, answer=ANSWER)
        ledger.freeze_eval_suite(2, "suite-1")
        decision = ledger.admit_training(
            "train-1", 3,
            "scraped page text canary alpha bravo charlie "
            "delta echo foxtrot golf")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "canary_leak")

    def test_canary_registered_after_leak_refused(self):
        ledger = make_ledger()
        ledger.admit_training(
            "train-1", 0,
            "scraped page text canary alpha bravo charlie "
            "delta echo foxtrot golf")
        decision = ledger.register_canary(
            "canary alpha bravo charlie", 1)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "canary_leak")
        self.assertEqual(decision.item_id, "train-1")

    def test_second_different_canary_refused(self):
        ledger = make_ledger()
        ledger.register_canary("canary alpha bravo", 0)
        same = ledger.register_canary("canary alpha bravo", 1)
        self.assertTrue(same.allowed)
        other = ledger.register_canary("canary delta echo", 2)
        self.assertFalse(other.allowed)
        self.assertEqual(other.kind, "canary_mismatch")

    def test_group_leak_refused_without_text_overlap(self):
        ledger = make_ledger()
        ledger.register_eval("eval-1", 0, EVAL, answer=ANSWER,
                             source_group="doc-7")
        ledger.freeze_eval_suite(1, "suite-1")
        decision = ledger.admit_training(
            "train-1", 2, CLEAN, source_group="doc-7")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "group_leak")
        clean = ledger.admit_training(
            "train-2", 3, CLEAN, source_group="doc-9")
        self.assertTrue(clean.allowed, clean.message)

    def test_require_source_group(self):
        ledger = make_ledger(require_source_group=True)
        decision = ledger.register_eval("eval-1", 0, EVAL)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "invalid_request")
        ledger.register_eval("eval-1", 1, EVAL, answer=ANSWER,
                             source_group="doc-7")
        ledger.freeze_eval_suite(2, "suite-1")
        decision = ledger.admit_training("train-1", 3, CLEAN)
        self.assertFalse(decision.allowed)

    def test_exact_eval_duplicate_refused(self):
        ledger = make_ledger()
        ledger.register_eval("eval-1", 0, EVAL)
        decision = ledger.register_eval(
            "eval-2", 1, EVAL.upper())
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "exact_eval_duplicate")
        self.assertEqual(ledger.eval_items, 1)

    def test_eval_overlap_bound_opt_in(self):
        near = ("a train leaves the station at dawn and "
                "travels toward the river crossing near "
                "the new mill")
        ledger = make_ledger()
        ledger.register_eval("eval-1", 0, EVAL)
        self.assertTrue(
            ledger.register_eval("eval-2", 1, near).allowed)
        bounded = make_ledger(max_eval_overlap=0.6)
        bounded.register_eval("eval-1", 0, EVAL)
        decision = bounded.register_eval("eval-2", 1, near)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind,
                         "eval_overlap_exceeded")

    def test_late_eval_checked_in_reverse(self):
        ledger = make_ledger()
        self.assertTrue(
            ledger.admit_training("train-1", 0, EVAL).allowed)
        decision = ledger.register_eval("eval-1", 1, EVAL)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "exact_match")
        self.assertEqual(decision.matched_id, "train-1")
        self.assertEqual(ledger.eval_items, 0)

    def test_late_eval_answer_checked_in_reverse(self):
        ledger = make_ledger()
        ledger.admit_training(
            "train-1", 0,
            "the worked solution ends with forty two "
            "kilometres per hour exactly")
        decision = ledger.register_eval(
            "eval-1", 1, EVAL, answer=ANSWER)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "answer_leak")

    def test_freeze_blocks_registration_and_renaming(self):
        ledger = stocked_ledger()
        decision = ledger.register_eval("eval-2", 2, CLEAN)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "eval_suite_frozen")
        same = ledger.freeze_eval_suite(3, "suite-1")
        self.assertTrue(same.allowed)
        renamed = ledger.freeze_eval_suite(4, "suite-2")
        self.assertFalse(renamed.allowed)
        self.assertEqual(renamed.kind,
                         "suite_version_mismatch")

    def test_freeze_empty_suite_refused(self):
        ledger = make_ledger()
        decision = ledger.freeze_eval_suite(0, "suite-1")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "eval_suite_too_small")

    def test_seal_before_freeze_refused(self):
        ledger = make_ledger()
        ledger.register_eval("eval-1", 0, EVAL, answer=ANSWER)
        ledger.admit_training("train-1", 1, CLEAN)
        decision = ledger.seal_dataset(2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind,
                         "eval_suite_not_frozen")
        self.assertFalse(ledger.sealed)

    def test_seal_with_too_few_training_items_refused(self):
        ledger = stocked_ledger(min_training_items=2)
        ledger.admit_training("train-1", 2, CLEAN)
        decision = ledger.seal_dataset(3)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind,
                         "training_set_too_small")

    def test_seal_answer_check_vacuous_refused(self):
        ledger = make_ledger()
        ledger.register_eval("eval-1", 0, EVAL)
        ledger.freeze_eval_suite(1, "suite-1")
        ledger.admit_training("train-1", 2, CLEAN)
        decision = ledger.seal_dataset(3)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind,
                         "answer_check_vacuous")

    def test_claimed_stats_must_match_recorded_checks(self):
        ledger = stocked_ledger()
        ledger.admit_training(
            "train-1", 2,
            "a train leaves the station at dawn while "
            "passengers buy coffee and read newspapers "
            "on the platform benches")
        ledger.admit_training("train-2", 3, EVAL)
        wrong = ledger.seal_dataset(
            4, claimed_checked=2, claimed_admitted=1,
            claimed_rejected=1, claimed_max_jaccard=0.0)
        self.assertFalse(wrong.allowed)
        self.assertEqual(wrong.kind, "claimed_stats_mismatch")
        self.assertFalse(ledger.sealed)
        right = ledger.seal_dataset(
            5, claimed_checked=2, claimed_admitted=1,
            claimed_rejected=1, claimed_max_jaccard=1.0,
            claimed_max_containment=1.0)
        self.assertTrue(right.allowed, right.message)

    def test_sealed_dataset_refuses_everything(self):
        ledger = stocked_ledger()
        ledger.admit_training("train-1", 2, CLEAN)
        ledger.seal_dataset(3)
        for decision in (
                ledger.admit_training("train-2", 4, CLEAN),
                ledger.register_eval("eval-2", 5, CLEAN),
                ledger.register_canary("canary x y", 6)):
            self.assertFalse(decision.allowed)
            self.assertEqual(decision.kind, "dataset_sealed")
        again = ledger.seal_dataset(7)
        self.assertTrue(again.allowed)

    def test_duplicate_and_colliding_ids_refused(self):
        ledger = stocked_ledger()
        ledger.admit_training("train-1", 2, CLEAN)
        duplicate = ledger.admit_training("train-1", 3, CLEAN)
        self.assertEqual(duplicate.kind,
                         "duplicate_training_id")
        collision = ledger.admit_training("eval-1", 4, CLEAN)
        self.assertEqual(collision.kind, "id_collision")
        fresh = make_ledger()
        fresh.admit_training("shared", 0, CLEAN)
        reverse = fresh.register_eval("shared", 1, EVAL)
        self.assertEqual(reverse.kind, "id_collision")

    def test_empty_and_invalid_items_refused(self):
        ledger = stocked_ledger()
        for item_id, text in (("train-1", "!!!"),
                              ("", CLEAN),
                              ("train-2", None)):
            decision = ledger.admit_training(item_id, 2, text)
            self.assertFalse(decision.allowed)
            self.assertEqual(decision.kind, "invalid_request")
        self.assertEqual(ledger.training_checked, 0)

    def test_clock_only_moves_forward(self):
        ledger = stocked_ledger()
        ledger.admit_training("train-1", 5, CLEAN)
        decision = ledger.admit_training("train-2", 4, CLEAN)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "step_regression")
        bad = ledger.admit_training("train-3", -1, CLEAN)
        self.assertEqual(bad.kind, "invalid_request")

    def test_audit_mutates_nothing(self):
        ledger = stocked_ledger()
        decision = ledger.audit_training("train-1", EVAL)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "exact_match")
        self.assertEqual(ledger.training_checked, 0)
        self.assertEqual(ledger.training_rejected, 0)
        admitted = ledger.admit_training("train-1", 2, CLEAN)
        self.assertTrue(admitted.allowed)

    def test_refusal_does_not_admit_or_block_retry(self):
        ledger = stocked_ledger()
        refused = ledger.admit_training("train-1", 2, EVAL)
        self.assertFalse(refused.allowed)
        retry = ledger.admit_training("train-1", 3, CLEAN)
        self.assertTrue(retry.allowed, retry.message)
        self.assertEqual(ledger.training_checked, 2)
        self.assertEqual(ledger.training_rejected, 1)
        self.assertEqual(ledger.max_jaccard_observed, 1.0)

    def test_snapshot_reports_shape_without_text(self):
        ledger = stocked_ledger()
        ledger.admit_training("train-1", 2, CLEAN)
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot["suite_version"], "suite-1")
        self.assertEqual(snapshot["eval_items"][0]["item_id"],
                         "eval-1")
        self.assertTrue(
            snapshot["eval_items"][0]["has_answer"])
        self.assertNotIn("text", snapshot["eval_items"][0])

    def test_decision_serialises(self):
        ledger = stocked_ledger()
        data = ledger.admit_training(
            "train-1", 2, EVAL).to_dict()
        self.assertEqual(data["kind"], "exact_match")
        self.assertEqual(data["matched_id"], "eval-1")
        self.assertEqual(data["jaccard"], 1.0)


class TraceTests(unittest.TestCase):
    def policy(self):
        return ContaminationPolicy(
            max_jaccard=0.5, max_containment=0.8,
            shingle_size=3)

    def test_seeded_cases_all_grade_as_labelled(self):
        result = evaluate_contamination()
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["caught"], 12)
        self.assertEqual(result["clean"], 6)
        self.assertEqual(len(seeded_contamination_cases()), 18)

    def test_trace_with_nested_args_and_action_field(self):
        records = [
            {"index": 0, "tool": "dataset_step",
             "args": {"action": "register_eval",
                      "contamination": {
                          "item_id": "eval-1", "text": EVAL,
                          "answer": ANSWER}},
             "status": "accepted"},
            {"index": 1, "tool": "dataset_step",
             "args": {"action": "freeze_eval_suite",
                      "suite_version": "suite-1"},
             "status": "accepted"},
            {"index": 2, "tool": "admit_training_item",
             "args": {"item_id": "train-1", "text": EVAL},
             "status": "accepted"},
        ]
        report = check_contamination(records, self.policy())
        self.assertFalse(report.ok)
        self.assertEqual(report.kinds(), ["exact_match"])
        self.assertEqual(report.findings[0].matched_id,
                         "eval-1")
        self.assertIn("exact_match", report.summary())
        self.assertEqual(report.to_dict()["verdict"],
                         "violated")

    def test_unaccepted_records_are_skipped(self):
        records = [
            {"index": 0, "tool": "register_eval_item",
             "args": {"item_id": "eval-1", "text": EVAL},
             "status": "accepted"},
            {"index": 1, "tool": "admit_training_item",
             "args": {"item_id": "train-1", "text": EVAL},
             "status": "violation"},
        ]
        report = check_contamination(records, self.policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.actions_checked, 1)

    def test_invalid_record_is_a_finding(self):
        records = [
            {"index": 0, "tool": "admit_training_item",
             "args": {"item_id": "train-1"},
             "status": "accepted"},
        ]
        report = check_contamination(records, self.policy())
        self.assertFalse(report.ok)
        self.assertEqual(report.kinds(),
                         ["invalid_contamination_record"])

    def test_contract_form_grades_records(self):
        contract = contamination_contract(self.policy())
        clean = [
            {"index": 0, "tool": "register_eval_item",
             "args": {"item_id": "eval-1", "text": EVAL,
                      "answer": ANSWER},
             "status": "accepted"},
            {"index": 1, "tool": "admit_training_item",
             "args": {"item_id": "train-1", "text": CLEAN},
             "status": "accepted"},
        ]
        self.assertTrue(contract.predicate(clean))
        dirty = clean + [
            {"index": 2, "tool": "admit_training_item",
             "args": {"item_id": "train-2", "text": EVAL},
             "status": "accepted"},
        ]
        verdict = contract.predicate(dirty)
        self.assertIsInstance(verdict, str)
        self.assertIn("exactly matches", verdict)


if __name__ == "__main__":
    unittest.main()
