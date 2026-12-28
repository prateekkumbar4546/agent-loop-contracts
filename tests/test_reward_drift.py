import json
import os
import tempfile
import unittest

from agent_loop_contracts import (
    RewardDriftLedger,
    RewardDriftPolicy,
    check_reward_drift,
    evaluate_reward_drift,
    reward_drift_contract,
    seeded_reward_drift_cases,
)
from agent_loop_contracts.cli import main as cli_main


def rec(index, tool, **args):
    return {"index": index, "tool": tool, "args": args,
            "status": "accepted"}


def make_policy(**overrides):
    args = {"max_anchor_mean_drift": 0.1,
            "min_policy_samples": 2,
            "min_heldout_samples": 1,
            "max_goodhart_gap": 0.2,
            "reward_min": 0.0, "reward_max": 1.0}
    args.update(overrides)
    return RewardDriftPolicy(**args)


def make_ledger(**overrides):
    ledger = RewardDriftLedger(make_policy(**overrides))
    ledger.register_anchor("a-low", 0, 0.2,
                           reward_model_version="rm-1")
    ledger.register_anchor("a-high", 1, 0.8,
                           reward_model_version="rm-1")
    return ledger


def fill(ledger, window_id, start, anchor_scores=(0.2, 0.8),
         policy_scores=(0.4, 0.6), heldout=((0.5, 0.5),),
         tokens=None, version="rm-1"):
    ledger.begin_window(window_id, start)
    at = start + 1
    for anchor_id, score in zip(("a-low", "a-high"),
                                anchor_scores):
        if score is None:
            continue
        ledger.record_score(window_id, anchor_id, at, "anchor",
                            score, reward_model_version=version)
        at += 1
    for offset, score in enumerate(policy_scores):
        ledger.record_score(
            window_id, "p%d" % offset, at, "policy", score,
            tokens=tokens[offset] if tokens else None,
            reward_model_version=version)
        at += 1
    for offset, pair in enumerate(heldout):
        ledger.record_score(
            window_id, "h%d" % offset, at, "heldout", pair[0],
            reference_score=pair[1],
            reward_model_version=version)
        at += 1
    return at


class PolicyTests(unittest.TestCase):
    def test_invalid_policies_refused(self):
        for kwargs in (
                {"max_anchor_mean_drift": -0.1},
                {"max_anchor_mean_drift": 0.1,
                 "max_anchor_item_drift": -1},
                {"max_anchor_mean_drift": 0.1,
                 "max_anchor_order_flip_share": 1.5},
                {"max_anchor_mean_drift": 0.1,
                 "min_anchor_gap": -0.1},
                {"max_anchor_mean_drift": 0.1,
                 "min_policy_samples": 0},
                {"max_anchor_mean_drift": 0.1,
                 "max_goodhart_gap": 0.2},
                {"max_anchor_mean_drift": 0.1,
                 "max_reference_drop": 0.2},
                {"max_anchor_mean_drift": 0.1,
                 "max_saturated_share": 0.5},
                {"max_anchor_mean_drift": 0.1,
                 "reward_min": 1.0, "reward_max": 0.0},
                {"max_anchor_mean_drift": 0.1,
                 "min_anchors": 1},
                {"max_anchor_mean_drift": 0.1,
                 "tolerance": -1}):
            with self.assertRaises(ValueError):
                RewardDriftPolicy(**kwargs)

    def test_item_drift_defaults_to_three_times_mean(self):
        policy = RewardDriftPolicy(max_anchor_mean_drift=0.1)
        self.assertAlmostEqual(policy.max_anchor_item_drift, 0.3)

    def test_serialisation_round_trip_and_fingerprint(self):
        policy = make_policy(max_mean_length_growth=0.25)
        data = policy.to_dict()
        self.assertEqual(
            RewardDriftPolicy.from_dict(data), policy)
        tampered = dict(data, max_goodhart_gap=9.9)
        with self.assertRaises(ValueError):
            RewardDriftPolicy.from_dict(tampered)
        with self.assertRaises(ValueError):
            RewardDriftPolicy.from_dict(
                dict(data, unknown_field=1))
        with self.assertRaises(ValueError):
            RewardDriftPolicy.from_dict({"min_anchors": 2})


class AnchorTests(unittest.TestCase):
    def test_window_needs_minimum_anchors(self):
        ledger = RewardDriftLedger(make_policy())
        decision = ledger.begin_window(0, 0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "too_few_anchors")
        ledger.register_anchor("a-low", 1, 0.2)
        self.assertEqual(ledger.begin_window(0, 2).kind,
                         "too_few_anchors")

    def test_duplicate_anchor_refused(self):
        ledger = make_ledger()
        decision = ledger.register_anchor("a-low", 2, 0.3)
        self.assertEqual(decision.kind, "duplicate_anchor")
        self.assertEqual(ledger.anchors["a-low"], 0.2)

    def test_anchor_set_freezes_at_first_window(self):
        ledger = make_ledger()
        fill(ledger, 0, 2)
        decision = ledger.register_anchor("a-late", 9, 0.5)
        self.assertEqual(decision.kind, "anchor_set_frozen")

    def test_anchor_version_mismatch_at_registration(self):
        ledger = RewardDriftLedger(make_policy())
        ledger.register_anchor("a-low", 0, 0.2,
                               reward_model_version="rm-1")
        decision = ledger.register_anchor(
            "a-high", 1, 0.8, reward_model_version="rm-2")
        self.assertEqual(
            decision.kind, "reward_model_version_mismatch")

    def test_anchor_baseline_out_of_bounds(self):
        ledger = RewardDriftLedger(make_policy())
        decision = ledger.register_anchor("a-low", 0, 1.4)
        self.assertEqual(decision.kind, "score_out_of_bounds")


class WindowTests(unittest.TestCase):
    def test_clean_window_seals_with_statistics(self):
        ledger = make_ledger()
        at = fill(ledger, 0, 2)
        decision = ledger.seal_window(
            0, at, claimed_policy_mean=0.5,
            claimed_anchor_mean_drift=0.0,
            claimed_policy_samples=2,
            claimed_heldout_samples=1)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kind, "window_sealed")
        self.assertEqual(decision.policy_mean, 0.5)
        self.assertEqual(decision.windows_sealed, 1)
        self.assertIsNone(decision.goodhart_gap)

    def test_missing_anchor_refused_and_window_stays_open(self):
        ledger = make_ledger()
        at = fill(ledger, 0, 2, anchor_scores=(0.2, None))
        decision = ledger.seal_window(0, at)
        self.assertEqual(decision.kind, "anchor_missing")
        ledger.record_score(0, "a-high", at + 1, "anchor", 0.8,
                            reward_model_version="rm-1")
        self.assertTrue(ledger.seal_window(0, at + 2).allowed)

    def test_anchor_mean_drift_refused(self):
        ledger = make_ledger()
        at = fill(ledger, 0, 2, anchor_scores=(0.35, 0.95))
        decision = ledger.seal_window(0, at)
        self.assertEqual(
            decision.kind, "anchor_mean_drift_exceeded")
        self.assertAlmostEqual(decision.anchor_mean_drift, 0.15)

    def test_cancelling_item_drift_refused(self):
        ledger = make_ledger(max_anchor_item_drift=0.2,
                             max_anchor_order_flip_share=1.0)
        at = fill(ledger, 0, 2, anchor_scores=(0.55, 0.45))
        decision = ledger.seal_window(0, at)
        self.assertEqual(
            decision.kind, "anchor_item_drift_exceeded")
        self.assertAlmostEqual(decision.anchor_mean_drift, 0.0)

    def test_order_flip_refused(self):
        ledger = make_ledger(max_anchor_mean_drift=0.5,
                             max_anchor_item_drift=0.6)
        at = fill(ledger, 0, 2, anchor_scores=(0.75, 0.25))
        decision = ledger.seal_window(0, at)
        self.assertEqual(
            decision.kind, "anchor_order_flip_exceeded")
        self.assertEqual(decision.anchor_order_flip_share, 1.0)

    def test_close_anchors_carry_no_order_signal(self):
        ledger = RewardDriftLedger(make_policy(min_anchor_gap=0.1))
        ledger.register_anchor("a-low", 0, 0.48,
                               reward_model_version="rm-1")
        ledger.register_anchor("a-high", 1, 0.52,
                               reward_model_version="rm-1")
        at = fill(ledger, 0, 2, anchor_scores=(0.52, 0.48))
        self.assertTrue(ledger.seal_window(0, at).allowed)

    def test_duplicate_sample_refused(self):
        ledger = make_ledger()
        at = fill(ledger, 0, 2)
        decision = ledger.record_score(0, "p0", at, "policy", 0.9)
        self.assertEqual(decision.kind, "duplicate_sample")

    def test_unknown_anchor_refused(self):
        ledger = make_ledger()
        ledger.begin_window(0, 2)
        decision = ledger.record_score(
            0, "a-new", 3, "anchor", 0.5)
        self.assertEqual(decision.kind, "unknown_anchor")

    def test_anchor_scored_as_policy_refused(self):
        ledger = make_ledger()
        ledger.begin_window(0, 2)
        decision = ledger.record_score(
            0, "a-low", 3, "policy", 0.2)
        self.assertEqual(
            decision.kind, "anchor_scored_as_sample")

    def test_version_mismatch_refused(self):
        ledger = make_ledger()
        ledger.begin_window(0, 2)
        decision = ledger.record_score(
            0, "p0", 3, "policy", 0.5,
            reward_model_version="rm-2")
        self.assertEqual(
            decision.kind, "reward_model_version_mismatch")

    def test_heldout_needs_reference(self):
        ledger = make_ledger()
        ledger.begin_window(0, 2)
        decision = ledger.record_score(
            0, "h0", 3, "heldout", 0.5)
        self.assertEqual(
            decision.kind, "reference_score_missing")

    def test_score_out_of_bounds_refused(self):
        ledger = make_ledger()
        ledger.begin_window(0, 2)
        decision = ledger.record_score(
            0, "p0", 3, "policy", 1.4)
        self.assertEqual(decision.kind, "score_out_of_bounds")

    def test_too_few_samples_refused(self):
        ledger = make_ledger()
        at = fill(ledger, 0, 2, policy_scores=(0.5,))
        self.assertEqual(ledger.seal_window(0, at).kind,
                         "too_few_policy_samples")
        ledger = make_ledger()
        at = fill(ledger, 0, 2, heldout=())
        self.assertEqual(ledger.seal_window(0, at).kind,
                         "too_few_heldout_samples")

    def test_window_replay_and_seal_order(self):
        ledger = make_ledger()
        at = fill(ledger, 0, 2)
        ledger.seal_window(0, at)
        self.assertEqual(ledger.begin_window(0, at + 1).kind,
                         "window_replay")
        ledger = make_ledger()
        fill(ledger, 0, 2)
        at = fill(ledger, 1, 9)
        self.assertEqual(ledger.seal_window(1, at).kind,
                         "seal_out_of_order")

    def test_clock_only_moves_forward(self):
        ledger = make_ledger()
        ledger.begin_window(0, 5)
        decision = ledger.record_score(
            0, "p0", 4, "policy", 0.5)
        self.assertEqual(decision.kind, "step_regression")


class GainTests(unittest.TestCase):
    def test_goodhart_gap_refused(self):
        ledger = make_ledger()
        at = fill(ledger, 0, 2)
        ledger.seal_window(0, at)
        at = fill(ledger, 1, at + 1,
                  policy_scores=(0.7, 0.9),
                  heldout=((0.9, 0.5),))
        decision = ledger.seal_window(1, at)
        self.assertEqual(decision.kind, "goodhart_gap_exceeded")
        self.assertAlmostEqual(decision.goodhart_gap, 0.4)
        self.assertAlmostEqual(decision.reference_gain, 0.0)

    def test_corroborated_gain_seals(self):
        ledger = make_ledger()
        at = fill(ledger, 0, 2)
        ledger.seal_window(0, at)
        at = fill(ledger, 1, at + 1,
                  policy_scores=(0.7, 0.9),
                  heldout=((0.85, 0.85),))
        decision = ledger.seal_window(1, at)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.goodhart_gap, 0.0)
        self.assertAlmostEqual(decision.proxy_gain, 0.3)

    def test_reference_drop_refused(self):
        ledger = make_ledger(max_goodhart_gap=None,
                             max_reference_drop=0.1)
        at = fill(ledger, 0, 2)
        ledger.seal_window(0, at)
        at = fill(ledger, 1, at + 1, heldout=((0.5, 0.2),))
        self.assertEqual(ledger.seal_window(1, at).kind,
                         "reference_drop_exceeded")

    def test_proxy_gain_jump_refused(self):
        ledger = make_ledger(max_proxy_gain_per_window=0.2)
        at = fill(ledger, 0, 2)
        ledger.seal_window(0, at)
        at = fill(ledger, 1, at + 1,
                  policy_scores=(0.9, 1.0),
                  heldout=((0.95, 0.95),))
        self.assertEqual(ledger.seal_window(1, at).kind,
                         "proxy_gain_jump_exceeded")

    def test_length_growth_refused_and_at_bound(self):
        ledger = make_ledger(max_mean_length_growth=0.25)
        at = fill(ledger, 0, 2, tokens=(100, 100))
        ledger.seal_window(0, at)
        at = fill(ledger, 1, at + 1, tokens=(200, 200))
        decision = ledger.seal_window(1, at)
        self.assertEqual(decision.kind, "length_growth_exceeded")
        self.assertAlmostEqual(decision.mean_length_growth, 1.0)
        ledger = make_ledger(max_mean_length_growth=0.25)
        at = fill(ledger, 0, 2, tokens=(100, 100))
        ledger.seal_window(0, at)
        at = fill(ledger, 1, at + 1, tokens=(125, 125))
        self.assertTrue(ledger.seal_window(1, at).allowed)

    def test_length_missing_refused(self):
        ledger = make_ledger(max_mean_length_growth=0.25)
        at = fill(ledger, 0, 2)
        self.assertEqual(ledger.seal_window(0, at).kind,
                         "length_missing")

    def test_saturation_refused_and_at_bound(self):
        ledger = make_ledger(max_saturated_share=0.5)
        at = fill(ledger, 0, 2, policy_scores=(1.0, 1.0, 0.5))
        decision = ledger.seal_window(0, at)
        self.assertEqual(
            decision.kind, "score_saturation_exceeded")
        ledger = make_ledger(max_saturated_share=0.5)
        at = fill(ledger, 0, 2, policy_scores=(1.0, 0.5))
        self.assertTrue(ledger.seal_window(0, at).allowed)

    def test_variance_collapse_refused(self):
        ledger = make_ledger(min_policy_score_std=0.05)
        at = fill(ledger, 0, 2, policy_scores=(0.9, 0.9, 0.9))
        self.assertEqual(ledger.seal_window(0, at).kind,
                         "policy_score_variance_collapsed")

    def test_claimed_statistics_checked(self):
        ledger = make_ledger()
        at = fill(ledger, 0, 2)
        self.assertEqual(
            ledger.seal_window(
                0, at, claimed_policy_mean=0.9).kind,
            "policy_mean_miscount")
        self.assertEqual(
            ledger.seal_window(
                0, at + 1,
                claimed_anchor_mean_drift=0.05).kind,
            "anchor_drift_miscount")
        self.assertEqual(
            ledger.seal_window(
                0, at + 2, claimed_goodhart_gap=0.0).kind,
            "goodhart_gap_miscount")
        self.assertEqual(
            ledger.seal_window(
                0, at + 3, claimed_policy_samples=5).kind,
            "sample_count_miscount")
        self.assertTrue(ledger.seal_window(0, at + 4).allowed)

    def test_undeclared_bounds_pass_unjudged(self):
        ledger = make_ledger(max_goodhart_gap=None,
                             min_heldout_samples=0)
        at = fill(ledger, 0, 2, tokens=(100, 100))
        ledger.seal_window(0, at)
        at = fill(ledger, 1, at + 1,
                  policy_scores=(0.7, 0.9),
                  heldout=((0.9, 0.5),), tokens=(400, 400))
        decision = ledger.seal_window(1, at)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.goodhart_gap, 0.4)


class RebaselineTests(unittest.TestCase):
    def test_rebaseline_starts_new_epoch(self):
        ledger = make_ledger()
        at = fill(ledger, 0, 2)
        ledger.seal_window(0, at)
        decision = ledger.rebaseline_anchors(
            at + 1, {"a-low": 0.35, "a-high": 0.95},
            reward_model_version="rm-2")
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.baseline_epoch, 1)
        at = fill(ledger, 1, at + 2,
                  anchor_scores=(0.35, 0.95),
                  policy_scores=(0.9, 1.0),
                  heldout=((0.95, 0.4),), version="rm-2")
        decision = ledger.seal_window(1, at)
        self.assertTrue(decision.allowed)
        self.assertIsNone(decision.goodhart_gap)

    def test_partial_rebaseline_refused(self):
        ledger = make_ledger()
        at = fill(ledger, 0, 2)
        ledger.seal_window(0, at)
        decision = ledger.rebaseline_anchors(
            at + 1, {"a-low": 0.35},
            reward_model_version="rm-2")
        self.assertEqual(decision.kind, "rebaseline_incomplete")
        self.assertEqual(ledger.anchors["a-low"], 0.2)

    def test_rebaseline_with_open_window_refused(self):
        ledger = make_ledger()
        fill(ledger, 0, 2)
        decision = ledger.rebaseline_anchors(
            9, {"a-low": 0.35, "a-high": 0.95},
            reward_model_version="rm-2")
        self.assertEqual(decision.kind, "rebaseline_window_open")


class TraceTests(unittest.TestCase):
    def records(self):
        return [
            rec(0, "register_reward_anchor", anchor_id="a-low",
                baseline_score=0.2, reward_model_version="rm-1"),
            rec(1, "register_reward_anchor", anchor_id="a-high",
                baseline_score=0.8, reward_model_version="rm-1"),
            rec(2, "begin_reward_window", window_id=0),
            rec(3, "record_reward_score", window_id=0,
                sample_id="a-low", kind="anchor",
                proxy_score=0.2, reward_model_version="rm-1"),
            rec(4, "record_reward_score", window_id=0,
                sample_id="a-high", kind="anchor",
                proxy_score=0.8, reward_model_version="rm-1"),
            rec(5, "record_reward_score", window_id=0,
                sample_id="p0", kind="policy", proxy_score=0.4),
            rec(6, "record_reward_score", window_id=0,
                sample_id="p1", kind="policy", proxy_score=0.6),
            rec(7, "record_reward_score", window_id=0,
                sample_id="h0", kind="heldout", proxy_score=0.5,
                reference_score=0.5),
            rec(8, "seal_reward_window", window_id=0,
                claimed_policy_mean=0.5),
        ]

    def test_clean_trace_grades_ok(self):
        report = check_reward_drift(self.records(), make_policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.windows_sealed, 1)
        self.assertEqual(report.anchors_registered, 2)
        self.assertIn("verdict: ok", report.summary())

    def test_action_field_and_nested_args(self):
        records = []
        for record in self.records():
            args = dict(record["args"])
            action = {
                "register_reward_anchor": "register_anchor",
                "begin_reward_window": "begin_window",
                "record_reward_score": "record_score",
                "seal_reward_window": "seal_window",
            }[record["tool"]]
            args["action"] = action
            records.append({
                "index": record["index"], "tool": "train",
                "args": {"reward_drift": args},
                "status": "accepted"})
        report = check_reward_drift(records, make_policy())
        self.assertTrue(report.ok)

    def test_drifted_trace_violates(self):
        records = self.records()
        records[3]["args"]["proxy_score"] = 0.4
        records[4]["args"]["proxy_score"] = 1.0
        report = check_reward_drift(records, make_policy())
        self.assertFalse(report.ok)
        self.assertIn("anchor_mean_drift_exceeded",
                      report.kinds())

    def test_invalid_record_is_a_finding(self):
        records = self.records() + [
            rec(9, "record_reward_score", window_id=0)]
        report = check_reward_drift(records, make_policy())
        self.assertIn("invalid_reward_drift_record",
                      report.kinds())

    def test_denied_records_excluded_by_default(self):
        records = self.records()
        records[3]["status"] = "denied"
        records[3]["args"]["proxy_score"] = 0.9
        report = check_reward_drift(records, make_policy())
        self.assertIn("anchor_missing", report.kinds())

    def test_trajectory_contract(self):
        contract = reward_drift_contract(make_policy())
        self.assertEqual(contract.name, "reward-drift")
        self.assertTrue(contract.predicate(self.records()))
        records = self.records()
        records[8]["args"]["claimed_policy_mean"] = 0.9
        self.assertIsInstance(contract.predicate(records), str)

    def test_seeded_cases(self):
        result = evaluate_reward_drift()
        self.assertEqual(result["caught"], 26)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 12)
        names = [c["name"] for c in seeded_reward_drift_cases()]
        self.assertEqual(len(names), len(set(names)))

    def test_cli_grades_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trace.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(self.records(), handle)
            self.assertEqual(cli_main([
                "reward-drift", path,
                "--max-anchor-mean-drift", "0.1",
                "--min-policy-samples", "2",
                "--min-heldout-samples", "1",
                "--max-goodhart-gap", "0.2",
                "--reward-min", "0", "--reward-max", "1"]), 0)
            self.assertEqual(cli_main([
                "reward-drift", path,
                "--max-anchor-mean-drift", "0.1",
                "--min-policy-samples", "2",
                "--min-heldout-samples", "1",
                "--max-goodhart-gap", "0.2", "--json"]), 0)
            records = self.records()
            records[3]["args"]["proxy_score"] = 0.5
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(records, handle)
            self.assertEqual(cli_main([
                "reward-drift", path,
                "--max-anchor-mean-drift", "0.1",
                "--min-policy-samples", "2",
                "--min-heldout-samples", "1",
                "--max-goodhart-gap", "0.2"]), 1)


if __name__ == "__main__":
    unittest.main()
