import json
import math
import os
import tempfile
import unittest

from agent_loop_contracts import (
    GradClipLedger,
    GradClipPolicy,
    check_gradclip,
    clip_coefficient,
    evaluate_gradclip,
    gradclip_contract,
    post_clip_norm,
    scaled_group_norms,
    seeded_gradclip_cases,
    total_norm,
)
from agent_loop_contracts.cli import main as cli_main

GROUPS = {"embed": 3.0, "blocks": 4.0}


def claims(**overrides):
    base = {"claimed_total_norm": 5.0,
            "claimed_coefficient": 0.2,
            "claimed_post_norm": 1.0,
            "claimed_clipped": True,
            "claimed_group_post_norms": {"embed": 0.6,
                                         "blocks": 0.8}}
    base.update(overrides)
    return base


class TestPolicy(unittest.TestCase):
    def test_policy_defaults(self):
        policy = GradClipPolicy()
        self.assertEqual(policy.max_norm, 1.0)
        self.assertEqual(policy.norm_type, 2.0)

    def test_policy_rejects_bad_max_norm(self):
        with self.assertRaises(ValueError):
            GradClipPolicy(max_norm=0.0)

    def test_policy_rejects_bad_norm_type(self):
        with self.assertRaises(ValueError):
            GradClipPolicy(norm_type=3.0)

    def test_policy_accepts_inf_norm_type(self):
        policy = GradClipPolicy(norm_type="inf")
        self.assertTrue(math.isinf(policy.norm_type))

    def test_policy_rejects_negative_eps(self):
        with self.assertRaises(ValueError):
            GradClipPolicy(eps=-1e-6)

    def test_policy_rejects_repeated_groups(self):
        with self.assertRaises(ValueError):
            GradClipPolicy(expected_groups=("a", "a"))

    def test_policy_rejects_empty_group_name(self):
        with self.assertRaises(ValueError):
            GradClipPolicy(expected_groups=("",))

    def test_policy_groups_sorted(self):
        policy = GradClipPolicy(
            expected_groups=("blocks", "embed"))
        self.assertEqual(policy.expected_groups,
                         ("blocks", "embed"))

    def test_policy_rejects_group_cap_below_expected(self):
        with self.assertRaises(ValueError):
            GradClipPolicy(expected_groups=("a", "b"),
                           max_groups=1)

    def test_policy_rejects_bad_clip_rate(self):
        with self.assertRaises(ValueError):
            GradClipPolicy(max_clip_rate=1.5)

    def test_policy_rejects_non_bool_switch(self):
        with self.assertRaises(ValueError):
            GradClipPolicy(pin_settings="yes")

    def test_policy_round_trip(self):
        policy = GradClipPolicy(
            max_norm=0.5, norm_type="inf",
            expected_groups=("embed", "blocks"),
            max_clip_rate=0.25)
        again = GradClipPolicy.from_dict(policy.to_dict())
        self.assertEqual(again, policy)

    def test_policy_unknown_field_rejected(self):
        data = GradClipPolicy().to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            GradClipPolicy.from_dict(data)

    def test_policy_fingerprint_tamper_rejected(self):
        data = GradClipPolicy().to_dict()
        data["max_norm"] = 2.0
        with self.assertRaises(ValueError):
            GradClipPolicy.from_dict(data)


class TestArithmetic(unittest.TestCase):
    def test_total_norm_quadrature(self):
        self.assertEqual(total_norm(GROUPS), 5.0)

    def test_total_norm_p1(self):
        self.assertEqual(total_norm(GROUPS, 1.0), 7.0)

    def test_total_norm_pinf(self):
        self.assertEqual(total_norm(GROUPS, math.inf), 4.0)

    def test_total_norm_iterable_and_empty(self):
        self.assertEqual(total_norm([3.0, 4.0]), 5.0)
        self.assertEqual(total_norm({}), 0.0)

    def test_total_norm_rejects_negative(self):
        with self.assertRaises(ValueError):
            total_norm({"a": -1.0})

    def test_total_norm_rejects_bad_p(self):
        with self.assertRaises(ValueError):
            total_norm(GROUPS, 3.0)

    def test_coefficient_clips(self):
        self.assertAlmostEqual(
            clip_coefficient(5.0, 1.0), 0.2, places=6)

    def test_coefficient_within_cap_is_one(self):
        self.assertEqual(clip_coefficient(0.5, 1.0), 1.0)

    def test_coefficient_zero_total(self):
        self.assertEqual(clip_coefficient(0.0, 1.0), 1.0)

    def test_post_clip_norm_at_cap(self):
        self.assertAlmostEqual(
            post_clip_norm(5.0, 1.0), 1.0, places=6)

    def test_post_clip_norm_within_cap_unchanged(self):
        self.assertEqual(post_clip_norm(0.5, 1.0), 0.5)

    def test_scaled_group_norms_uniform(self):
        scaled = scaled_group_norms(GROUPS, 0.2)
        self.assertAlmostEqual(scaled["embed"], 0.6)
        self.assertAlmostEqual(scaled["blocks"], 0.8)


class TestLedger(unittest.TestCase):
    def setUp(self):
        self.ledger = GradClipLedger(GradClipPolicy())

    def test_clean_clipped_step(self):
        decision = self.ledger.verify_step(
            0, "run", 0, GROUPS, **claims())
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.total_norm, 5.0)
        self.assertTrue(decision.clipped)
        self.assertAlmostEqual(decision.post_norm, 1.0,
                               places=6)

    def test_clean_unclipped_step(self):
        decision = self.ledger.verify_step(
            0, "run", 0, {"embed": 0.3, "blocks": 0.4},
            claimed_total_norm=0.5,
            claimed_coefficient=1.0,
            claimed_post_norm=0.5,
            claimed_clipped=False)
        self.assertTrue(decision.allowed)
        self.assertFalse(decision.clipped)

    def test_per_group_clipping_refused(self):
        decision = self.ledger.verify_step(
            0, "run", 0, GROUPS,
            **claims(claimed_group_post_norms={
                "embed": 1.0, "blocks": 1.0}))
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind,
                         "nonuniform_group_scaling")

    def test_total_as_sum_refused(self):
        decision = self.ledger.verify_step(
            0, "run", 0, GROUPS,
            **claims(claimed_total_norm=7.0))
        self.assertEqual(
            decision.kind, "claimed_total_norm_mismatch")

    def test_scaled_total_refused(self):
        decision = self.ledger.verify_step(
            0, "run", 0, {"embed": 24.0, "blocks": 32.0},
            loss_scale=8.0, claimed_total_norm=40.0)
        self.assertEqual(decision.kind,
                         "scaled_total_norm_claimed")
        self.assertEqual(decision.total_norm, 5.0)
        self.assertEqual(decision.recorded_total_norm,
                         40.0)

    def test_loss_scale_unscaled_accepted(self):
        decision = self.ledger.verify_step(
            0, "run", 0, {"embed": 24.0, "blocks": 32.0},
            loss_scale=8.0, **claims())
        self.assertTrue(decision.allowed)

    def test_stale_total_refused(self):
        self.ledger.verify_step(0, "run", 0, GROUPS,
                                **claims())
        decision = self.ledger.verify_step(
            1, "run", 1, {"embed": 6.0, "blocks": 8.0},
            claimed_total_norm=5.0)
        self.assertEqual(decision.kind,
                         "stale_total_norm_claimed")

    def test_clip_not_applied_refused(self):
        decision = self.ledger.verify_step(
            0, "run", 0, GROUPS,
            **claims(claimed_coefficient=1.0))
        self.assertEqual(decision.kind,
                         "clip_not_applied")

    def test_clip_when_not_needed_refused(self):
        decision = self.ledger.verify_step(
            0, "run", 0, {"embed": 0.3, "blocks": 0.4},
            claimed_coefficient=0.5)
        self.assertEqual(
            decision.kind, "clip_applied_when_not_needed")

    def test_coefficient_above_one_refused(self):
        decision = self.ledger.verify_step(
            0, "run", 0, GROUPS,
            **claims(claimed_coefficient=1.5))
        self.assertEqual(decision.kind,
                         "coefficient_above_one")

    def test_post_above_max_refused(self):
        decision = self.ledger.verify_step(
            0, "run", 0, GROUPS,
            **claims(claimed_post_norm=2.0))
        self.assertEqual(decision.kind,
                         "post_norm_above_max")

    def test_missing_group_refused(self):
        ledger = GradClipLedger(GradClipPolicy(
            expected_groups=("embed", "blocks")))
        decision = ledger.verify_step(
            0, "run", 0, {"embed": 3.0})
        self.assertEqual(decision.kind, "missing_group")

    def test_nonfinite_skipped_accepted(self):
        decision = self.ledger.verify_step(
            0, "run", 0, {"embed": "inf", "blocks": 4.0},
            skipped=True)
        self.assertTrue(decision.allowed)
        self.assertTrue(decision.skipped)

    def test_nonfinite_not_skipped_refused(self):
        decision = self.ledger.verify_step(
            0, "run", 0,
            {"embed": float("nan"), "blocks": 4.0})
        self.assertEqual(decision.kind,
                         "nonfinite_not_skipped")

    def test_skipped_without_nonfinite_refused(self):
        decision = self.ledger.verify_step(
            0, "run", 0, GROUPS, skipped=True)
        self.assertEqual(decision.kind,
                         "skipped_without_nonfinite")

    def test_step_gap_refused(self):
        self.ledger.verify_step(0, "run", 0, GROUPS,
                                **claims())
        decision = self.ledger.verify_step(
            1, "run", 2, GROUPS, **claims())
        self.assertEqual(decision.kind, "step_gap")

    def test_refused_step_does_not_advance(self):
        self.ledger.verify_step(
            0, "run", 0, GROUPS,
            **claims(claimed_total_norm=7.0))
        decision = self.ledger.verify_step(
            1, "run", 0, GROUPS, **claims())
        self.assertTrue(decision.allowed)

    def test_audit_does_not_mutate(self):
        decision = self.ledger.audit_step(
            0, "run", 0, GROUPS, **claims())
        self.assertTrue(decision.allowed)
        again = self.ledger.verify_step(
            0, "run", 0, GROUPS, **claims())
        self.assertTrue(again.allowed)
        self.assertEqual(again.steps, 1)

    def test_finish_counts_checked(self):
        self.ledger.verify_step(0, "run", 0, GROUPS,
                                **claims())
        decision = self.ledger.verify_finish(
            1, "run", claimed_steps=1,
            claimed_clipped_steps=1,
            claimed_skipped_steps=0,
            claimed_clip_rate=1.0)
        self.assertTrue(decision.allowed)
        self.assertTrue(decision.finished)

    def test_finish_count_mismatch_refused(self):
        self.ledger.verify_step(0, "run", 0, GROUPS,
                                **claims())
        decision = self.ledger.verify_finish(
            1, "run", claimed_clipped_steps=0)
        self.assertEqual(
            decision.kind,
            "claimed_clipped_steps_mismatch")

    def test_step_after_finish_refused(self):
        self.ledger.verify_step(0, "run", 0, GROUPS,
                                **claims())
        self.ledger.verify_finish(1, "run")
        decision = self.ledger.verify_step(
            2, "run", 1, GROUPS, **claims())
        self.assertEqual(decision.kind, "run_finished")

    def test_max_norm_override_refused_by_default(self):
        decision = self.ledger.verify_step(
            0, "run", 0, GROUPS, max_norm=5.0)
        self.assertEqual(decision.kind,
                         "max_norm_mismatch")

    def test_override_pinned_when_allowed(self):
        ledger = GradClipLedger(GradClipPolicy(
            allow_max_norm_override=True))
        first = ledger.verify_step(
            0, "run", 0, GROUPS, max_norm=2.0,
            claimed_coefficient=0.4,
            claimed_post_norm=2.0)
        self.assertTrue(first.allowed)
        second = ledger.verify_step(
            1, "run", 1, GROUPS, max_norm=1.0)
        self.assertEqual(second.kind, "settings_changed")

    def test_clip_rate_cap_at_finish(self):
        ledger = GradClipLedger(GradClipPolicy(
            max_clip_rate=0.5))
        ledger.verify_step(0, "run", 0, GROUPS, **claims())
        decision = ledger.verify_finish(1, "run")
        self.assertEqual(decision.kind,
                         "clip_rate_exceeded")

    def test_decision_serialises(self):
        decision = self.ledger.verify_step(
            0, "run", 0, GROUPS, **claims())
        data = decision.to_dict()
        self.assertEqual(data["total_norm"], 5.0)
        json.dumps(data)


class TestCheckAndSeeded(unittest.TestCase):
    def test_check_records_flat(self):
        records = [
            {"tool": "gradclip_step",
             "args": {"at": 0, "run_id": "run", "step": 0,
                      "group_norms": GROUPS, **claims()}},
            {"tool": "gradclip_finish",
             "args": {"at": 1, "run_id": "run",
                      "claimed_steps": 1}},
        ]
        report = check_gradclip(records, GradClipPolicy())
        self.assertTrue(report.ok)
        self.assertEqual(report.clipped_steps, 1)
        self.assertEqual(report.finished_runs, 1)

    def test_check_records_nested_action(self):
        records = [
            {"tool": "train",
             "args": {"gradclip": {
                 "action": "step", "at": 0,
                 "run_id": "run", "step": 0,
                 "group_norms": GROUPS,
                 "claimed_total_norm": 7.0}}},
        ]
        report = check_gradclip(records, GradClipPolicy())
        self.assertFalse(report.ok)
        self.assertIn("claimed_total_norm_mismatch",
                      report.kinds())

    def test_check_ignores_unrelated_records(self):
        records = [{"tool": "publish", "args": {}}]
        report = check_gradclip(records, GradClipPolicy())
        self.assertTrue(report.ok)
        self.assertEqual(report.records_checked, 0)

    def test_contract_predicate(self):
        contract = gradclip_contract(GradClipPolicy())
        records = [
            {"tool": "gradclip_step",
             "args": {"at": 0, "run_id": "run", "step": 0,
                      "group_norms": GROUPS,
                      "claimed_group_post_norms": {
                          "embed": 1.0, "blocks": 1.0}}},
        ]
        verdict = contract.predicate(records)
        self.assertIsInstance(verdict, str)
        self.assertIn("nonuniform_group_scaling", verdict)

    def test_seeded_cases_all_caught(self):
        result = evaluate_gradclip()
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["caught"], 42)
        self.assertEqual(result["clean"], 12)

    def test_seeded_kinds_match(self):
        for case in seeded_gradclip_cases():
            if not case["planted"]:
                continue
            report = check_gradclip(case["records"],
                                    case["policy"])
            self.assertIn(case["kind"], report.kinds(),
                          case["name"])

    def test_report_summary_and_dict(self):
        report = check_gradclip([], GradClipPolicy())
        self.assertIn("verdict: ok", report.summary())
        json.dumps(report.to_dict())


class TestCli(unittest.TestCase):
    def _trace(self, records):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False)
        json.dump(records, handle)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_cli_clean_trace_exits_zero(self):
        path = self._trace([
            {"tool": "gradclip_step",
             "args": {"at": 0, "run_id": "run", "step": 0,
                      "group_norms": GROUPS, **claims()}},
            {"tool": "gradclip_finish",
             "args": {"at": 1, "run_id": "run",
                      "claimed_steps": 1}},
        ])
        self.assertEqual(cli_main(["gradclip", path]), 0)

    def test_cli_planted_trace_exits_one(self):
        path = self._trace([
            {"tool": "gradclip_step",
             "args": {"at": 0, "run_id": "run", "step": 0,
                      "group_norms": GROUPS,
                      "claimed_total_norm": 7.0}},
        ])
        self.assertEqual(
            cli_main(["gradclip", path, "--json"]), 1)

    def test_cli_expected_groups_option(self):
        path = self._trace([
            {"tool": "gradclip_step",
             "args": {"at": 0, "run_id": "run", "step": 0,
                      "group_norms": {"embed": 3.0}}},
        ])
        self.assertEqual(
            cli_main(["gradclip", path,
                      "--expected-groups",
                      "embed,blocks"]), 1)


if __name__ == "__main__":
    unittest.main()
