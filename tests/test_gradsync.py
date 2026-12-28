import json
import os
import tempfile
import unittest

from agent_loop_contracts import (
    GradientSyncLedger,
    GradientSyncPolicy,
    check_gradient_sync,
    evaluate_gradient_sync,
    gradient_sync_contract,
    seeded_gradient_sync_cases,
)
from agent_loop_contracts.cli import main as cli_main


def rec(index, tool, **args):
    return {"index": index, "tool": tool, "args": args,
            "status": "accepted"}


def fill(ledger, step_id, start, counts=(10, 10, 10, 10),
         versions=None, scales=None, **shared):
    ledger.begin_step(step_id, start)
    at = start + 1
    for rank, count in enumerate(counts):
        ledger.contribute(
            step_id, rank, at,
            (versions or [0] * len(counts))[rank], count,
            scale=(scales or [1.0] * len(counts))[rank],
            **shared)
        at += 1
    return at


class PolicyTests(unittest.TestCase):
    def test_invalid_policies_refused(self):
        for kwargs in (
                {"world_size": 1},
                {"world_size": 4, "max_staleness": -1},
                {"world_size": 4, "max_version_spread": -1},
                {"world_size": 4, "weighting": "median"},
                {"world_size": 4, "min_participants": 3},
                {"world_size": 4, "allow_partial": True,
                 "min_participants": 5},
                {"world_size": 4, "max_grad_norm": 0},
                {"world_size": 4, "max_sample_imbalance": 0.5},
                {"world_size": 4, "scale_tolerance": -1},
                {"world_size": 4,
                 "initial_weight_version": -1}):
            with self.assertRaises(ValueError):
                GradientSyncPolicy(**kwargs)

    def test_defaults(self):
        policy = GradientSyncPolicy(world_size=4)
        self.assertEqual(policy.min_participants, 4)
        self.assertEqual(policy.max_version_spread, 0)
        partial = GradientSyncPolicy(
            world_size=4, allow_partial=True)
        self.assertEqual(partial.min_participants, 3)
        stale = GradientSyncPolicy(
            world_size=4, max_staleness=2)
        self.assertEqual(stale.max_version_spread, 2)

    def test_expected_weights(self):
        sample = GradientSyncPolicy(world_size=4)
        self.assertEqual(sample.expected_weight(30, 60, 4), 0.5)
        equal = GradientSyncPolicy(
            world_size=4, weighting="equal")
        self.assertEqual(equal.expected_weight(30, 60, 4), 0.25)
        summed = GradientSyncPolicy(
            world_size=4, weighting="sum")
        self.assertEqual(summed.expected_weight(30, 60, 4), 1.0)

    def test_serialisation_round_trip_and_fingerprint(self):
        policy = GradientSyncPolicy(
            world_size=8, max_staleness=1, allow_partial=True,
            min_participants=6, max_grad_norm=5.0)
        data = policy.to_dict()
        self.assertEqual(
            GradientSyncPolicy.from_dict(data), policy)
        data["world_size"] = 4
        with self.assertRaises(ValueError):
            GradientSyncPolicy.from_dict(data)
        with self.assertRaises(ValueError):
            GradientSyncPolicy.from_dict(
                {"world_size": 4, "surprise": 1})
        with self.assertRaises(ValueError):
            GradientSyncPolicy.from_dict({})


class LedgerTests(unittest.TestCase):
    def test_synchronous_step_seals_and_advances_version(self):
        ledger = GradientSyncLedger(
            GradientSyncPolicy(world_size=4))
        at = fill(ledger, 0, 0)
        decision = ledger.seal_step(
            0, at, claimed_participants=[0, 1, 2, 3],
            claimed_total_samples=40, claimed_missing=[],
            claimed_new_weight_version=1)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kind, "step_sealed")
        self.assertEqual(decision.total_samples, 40)
        self.assertEqual(ledger.current_weight_version, 1)
        self.assertEqual(ledger.steps_sealed, 1)
        step = ledger.get(0)
        self.assertTrue(step.sealed)
        self.assertEqual(step.new_weight_version, 1)
        self.assertEqual(step.participants, (0, 1, 2, 3))

    def test_partial_all_reduce_refused_and_mutates_nothing(self):
        ledger = GradientSyncLedger(
            GradientSyncPolicy(world_size=4))
        at = fill(ledger, 0, 0, counts=(10, 10, 10))
        decision = ledger.seal_step(0, at)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "partial_all_reduce")
        self.assertEqual(decision.missing, (3,))
        self.assertEqual(ledger.current_weight_version, 0)
        ledger.contribute(0, 3, at + 1, 0, 10)
        self.assertTrue(ledger.seal_step(0, at + 2).allowed)

    def test_declared_partial_at_minimum_seals(self):
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4, allow_partial=True,
            min_participants=3, weighting="equal"))
        at = fill(ledger, 0, 0, counts=(10, 10, 10))
        decision = ledger.seal_step(
            0, at, claimed_missing=[3])
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.missing, (3,))

    def test_partial_below_minimum_refused(self):
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4, allow_partial=True,
            min_participants=3, weighting="equal"))
        at = fill(ledger, 0, 0, counts=(10, 10))
        decision = ledger.seal_step(0, at)
        self.assertEqual(decision.kind, "too_few_participants")

    def test_uneven_shards_need_corrected_scales(self):
        ledger = GradientSyncLedger(
            GradientSyncPolicy(world_size=4))
        at = fill(ledger, 0, 0, counts=(30, 10, 10, 10))
        decision = ledger.seal_step(0, at)
        self.assertFalse(decision.allowed)
        self.assertEqual(
            decision.kind, "loss_scaling_mismatch")
        self.assertEqual(decision.rank, 0)
        self.assertAlmostEqual(decision.effective_weight, 0.25)
        self.assertAlmostEqual(decision.expected_weight, 0.5)

    def test_corrected_scales_and_fractional_spelling_pass(self):
        counts = (30, 10, 10, 10)
        ledger = GradientSyncLedger(
            GradientSyncPolicy(world_size=4))
        at = fill(ledger, 0, 0, counts=counts,
                  scales=[4.0 * c / 60 for c in counts])
        self.assertTrue(ledger.seal_step(0, at).allowed)
        ledger = GradientSyncLedger(
            GradientSyncPolicy(world_size=4))
        at = fill(ledger, 0, 0, counts=counts,
                  scales=[c / 60.0 for c in counts])
        self.assertTrue(
            ledger.seal_step(0, at, divisor=1.0).allowed)

    def test_equal_and_sum_weightings(self):
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4, weighting="equal"))
        at = fill(ledger, 0, 0, counts=(30, 10, 10, 10))
        self.assertTrue(ledger.seal_step(0, at).allowed)
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4, weighting="sum"))
        at = fill(ledger, 0, 0)
        refused = ledger.seal_step(0, at, divisor=4.0)
        self.assertEqual(refused.kind, "loss_scaling_mismatch")
        self.assertTrue(ledger.seal_step(0, at + 1).allowed)

    def test_stale_and_future_gradients_refused(self):
        ledger = GradientSyncLedger(
            GradientSyncPolicy(world_size=4))
        at = fill(ledger, 0, 0)
        ledger.seal_step(0, at)
        ledger.begin_step(1, at + 1)
        stale = ledger.contribute(1, 0, at + 2, 0, 10)
        self.assertEqual(stale.kind, "stale_gradient")
        future = ledger.contribute(1, 0, at + 3, 2, 10)
        self.assertEqual(future.kind, "future_gradient")
        self.assertEqual(ledger.get(1).participants, ())

    def test_staleness_at_bound_and_spread_bound(self):
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4, max_staleness=1,
            max_version_spread=1))
        at = fill(ledger, 0, 0)
        ledger.seal_step(0, at)
        at = fill(ledger, 1, at + 1, versions=[0, 1, 1, 1])
        self.assertTrue(ledger.seal_step(1, at).allowed)

    def test_version_spread_refused_at_seal(self):
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4, max_staleness=2,
            max_version_spread=1))
        at = fill(ledger, 0, 0)
        ledger.seal_step(0, at)
        at = fill(ledger, 1, at + 1, versions=[1, 1, 1, 1])
        ledger.seal_step(1, at)
        at = fill(ledger, 2, at + 1, versions=[0, 2, 2, 2])
        decision = ledger.seal_step(2, at)
        self.assertEqual(
            decision.kind, "version_spread_exceeded")

    def test_duplicate_unknown_and_zero_sample_refused(self):
        ledger = GradientSyncLedger(
            GradientSyncPolicy(world_size=4))
        ledger.begin_step(0, 0)
        ledger.contribute(0, 0, 1, 0, 10)
        self.assertEqual(
            ledger.contribute(0, 0, 2, 0, 10).kind,
            "duplicate_contribution")
        self.assertEqual(
            ledger.contribute(0, 4, 3, 0, 10).kind,
            "unknown_rank")
        self.assertEqual(
            ledger.contribute(0, 1, 4, 0, 0).kind,
            "invalid_sample_count")
        self.assertEqual(ledger.get(0).participants, (0,))

    def test_claims_checked_exactly(self):
        ledger = GradientSyncLedger(
            GradientSyncPolicy(world_size=4))
        at = fill(ledger, 0, 0)
        self.assertEqual(
            ledger.seal_step(
                0, at, claimed_total_samples=64).kind,
            "total_samples_miscount")
        self.assertEqual(
            ledger.seal_step(
                0, at + 1,
                claimed_participants=[0, 1, 2]).kind,
            "participant_miscount")
        self.assertEqual(
            ledger.seal_step(
                0, at + 2, claimed_missing=[3]).kind,
            "missing_rank_miscount")
        self.assertEqual(
            ledger.seal_step(
                0, at + 3,
                claimed_new_weight_version=2).kind,
            "weight_version_miscount")
        self.assertTrue(ledger.seal_step(0, at + 4).allowed)

    def test_replica_divergence_and_incomplete_claim(self):
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4, require_checksum_agreement=True))
        at = fill(ledger, 0, 0)
        self.assertEqual(
            ledger.seal_step(0, at).kind, "checksum_missing")
        self.assertEqual(
            ledger.seal_step(0, at + 1, synced_checksums={
                0: "aaa", 1: "aaa", 2: "aaa"}).kind,
            "checksum_claim_incomplete")
        self.assertEqual(
            ledger.seal_step(0, at + 2, synced_checksums={
                0: "aaa", 1: "aaa", 2: "aaa",
                3: "bbb"}).kind,
            "replica_divergence")
        agreed = {rank: "aaa" for rank in range(4)}
        self.assertTrue(ledger.seal_step(
            0, at + 3, synced_checksums=agreed).allowed)

    def test_loss_scale_agreement(self):
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4,
            require_loss_scale_agreement=True))
        ledger.begin_step(0, 0)
        for rank, scale in enumerate(
                (1024.0, 1024.0, 512.0, 1024.0)):
            ledger.contribute(
                0, rank, 1 + rank, 0, 10, loss_scale=scale)
        self.assertEqual(
            ledger.seal_step(0, 5).kind,
            "loss_scale_disagreement")

    def test_loss_scale_missing(self):
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4,
            require_loss_scale_agreement=True))
        at = fill(ledger, 0, 0)
        self.assertEqual(
            ledger.seal_step(0, at).kind, "loss_scale_missing")

    def test_undeclared_loss_scales_pass_unjudged(self):
        # Honest limit family: no agreement policy, no judgement.
        ledger = GradientSyncLedger(
            GradientSyncPolicy(world_size=4))
        ledger.begin_step(0, 0)
        for rank, scale in enumerate(
                (1024.0, 512.0, 1024.0, 1024.0)):
            ledger.contribute(
                0, rank, 1 + rank, 0, 10, loss_scale=scale)
        self.assertTrue(ledger.seal_step(0, 5).allowed)

    def test_grad_norm_bound(self):
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4, max_grad_norm=5.0))
        at = fill(ledger, 0, 0, grad_norm=5.0)
        self.assertTrue(ledger.seal_step(0, at).allowed)
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4, max_grad_norm=5.0))
        at = fill(ledger, 0, 0, grad_norm=9.0)
        self.assertEqual(
            ledger.seal_step(0, at).kind, "grad_norm_exceeded")
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4, max_grad_norm=5.0))
        at = fill(ledger, 0, 0)
        self.assertEqual(
            ledger.seal_step(0, at).kind, "grad_norm_missing")

    def test_sample_imbalance_bound(self):
        counts = (40, 10, 10, 10)
        ledger = GradientSyncLedger(GradientSyncPolicy(
            world_size=4, max_sample_imbalance=2.0))
        at = fill(ledger, 0, 0, counts=counts,
                  scales=[4.0 * c / 70 for c in counts])
        self.assertEqual(
            ledger.seal_step(0, at).kind,
            "sample_imbalance_exceeded")

    def test_step_order_replay_and_clock(self):
        ledger = GradientSyncLedger(
            GradientSyncPolicy(world_size=4))
        at = fill(ledger, 0, 0)
        self.assertEqual(
            ledger.begin_step(0, at).kind, "already_begun")
        fill(ledger, 1, at + 1, versions=[1, 1, 1, 1])
        self.assertEqual(
            ledger.seal_step(1, at + 6).kind,
            "seal_out_of_order")
        self.assertTrue(ledger.seal_step(0, at + 7).allowed)
        self.assertEqual(
            ledger.begin_step(0, at + 8).kind, "step_replay")
        self.assertEqual(
            ledger.contribute(0, 0, at + 9, 0, 10).kind,
            "contribute_after_seal")
        self.assertEqual(
            ledger.begin_step(2, at).kind, "step_regression")
        self.assertTrue(ledger.seal_step(1, at + 10).allowed)
        self.assertEqual(ledger.current_weight_version, 2)

    def test_unknown_step_and_snapshot(self):
        ledger = GradientSyncLedger(
            GradientSyncPolicy(world_size=4))
        self.assertEqual(
            ledger.seal_step(9, 0).kind, "unknown_step")
        self.assertEqual(
            ledger.contribute(9, 0, 1, 0, 10).kind,
            "unknown_step")
        at = fill(ledger, 0, 2)
        ledger.seal_step(0, at)
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot["steps_sealed"], 1)
        self.assertEqual(
            snapshot["steps"][0]["total_samples"], 40)
        json.dumps(snapshot)


class CheckTests(unittest.TestCase):
    def records(self, counts=(10, 10, 10, 10)):
        records = [rec(0, "begin_grad_step", step_id=0)]
        for rank, count in enumerate(counts):
            records.append(rec(
                1 + rank, "contribute_gradient", step_id=0,
                rank=rank, weight_version=0,
                sample_count=count))
        records.append(rec(9, "seal_grad_step", step_id=0))
        return records

    def test_clean_trace_grades_ok(self):
        report = check_gradient_sync(
            self.records(), GradientSyncPolicy(world_size=4))
        self.assertTrue(report.ok)
        self.assertEqual(report.steps_sealed, 1)
        self.assertEqual(report.total_samples, 40)
        self.assertEqual(report.current_weight_version, 1)
        self.assertEqual(report.max_staleness_observed, 0)
        json.dumps(report.to_dict())
        self.assertIn("verdict: ok", report.summary())

    def test_partial_trace_grades_violated(self):
        report = check_gradient_sync(
            self.records(counts=(10, 10, 10)),
            GradientSyncPolicy(world_size=4))
        self.assertFalse(report.ok)
        self.assertIn("partial_all_reduce", report.kinds())
        self.assertEqual(report.unsealed_steps, (0,))

    def test_action_and_nested_forms(self):
        records = [
            {"index": 0, "tool": "train",
             "args": {"gradsync": {"action": "begin_step",
                                   "step_id": 0}},
             "status": "accepted"},
        ]
        for rank in range(4):
            records.append({
                "index": 1 + rank, "tool": "train",
                "args": {"action": "contribute", "step_id": 0,
                         "rank": rank, "weight_version": 0,
                         "sample_count": 10},
                "status": "accepted"})
        records.append({
            "index": 9, "tool": "train",
            "args": {"action": "seal", "step_id": 0},
            "status": "accepted"})
        report = check_gradient_sync(
            records, GradientSyncPolicy(world_size=4))
        self.assertTrue(report.ok)

    def test_invalid_record_named(self):
        report = check_gradient_sync(
            [rec(0, "contribute_gradient", step_id=0)],
            GradientSyncPolicy(world_size=4))
        self.assertIn(
            "invalid_gradsync_record", report.kinds())

    def test_contract_form(self):
        contract = gradient_sync_contract(
            GradientSyncPolicy(world_size=4))
        self.assertIs(contract.predicate(self.records()), True)
        result = contract.predicate(
            self.records(counts=(10, 10, 10)))
        self.assertIn("missing rank", result)

    def test_seeded_cases_exact(self):
        result = evaluate_gradient_sync()
        self.assertEqual(result["caught"], 24)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 14)
        names = [c["name"]
                 for c in seeded_gradient_sync_cases()]
        self.assertEqual(len(names), len(set(names)))

    def test_cli_gradsync_clean_and_violated(self):
        with tempfile.TemporaryDirectory() as directory:
            clean = os.path.join(directory, "clean.json")
            with open(clean, "w", encoding="utf-8") as handle:
                json.dump(self.records(), handle)
            self.assertEqual(cli_main([
                "gradsync", clean, "--world-size", "4"]), 0)
            self.assertEqual(cli_main([
                "gradsync", clean, "--world-size", "4",
                "--json"]), 0)
            bad = os.path.join(directory, "bad.json")
            with open(bad, "w", encoding="utf-8") as handle:
                json.dump(
                    self.records(counts=(10, 10, 10)), handle)
            self.assertEqual(cli_main([
                "gradsync", bad, "--world-size", "4"]), 1)


if __name__ == "__main__":
    unittest.main()
