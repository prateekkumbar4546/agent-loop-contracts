import json
import os
import tempfile
import unittest

from agent_loop_contracts import (
    MoeLedger,
    MoePolicy,
    check_moe_routing,
    evaluate_moe,
    moe_contract,
    seeded_moe_cases,
)
from agent_loop_contracts.cli import main as cli_main


def policy(**overrides):
    values = {"num_experts": 4, "top_k": 2,
              "capacity_factor": 1.25,
              "max_expert_share": 0.6,
              "min_expert_share": 0.1,
              "max_load_imbalance": 2.5,
              "max_dropped_share": 0.125}
    values.update(overrides)
    return MoePolicy(**values)


def rec(index, tool, **args):
    return {"index": index, "tool": tool, "args": args,
            "status": "accepted"}


BALANCED = [((0, False), (1, False)),
            ((2, False), (3, False))] * 4

ONE_DROP = [
    ((0, True), (1, False)), ((0, False), (2, False)),
    ((0, False), (3, False)), ((0, False), (1, False)),
    ((0, False), (2, False)), ((0, False), (3, False)),
    ((1, False), (2, False)), ((1, False), (3, False)),
]


def fill(ledger, batch_id, start, spec, fingerprint=None,
         version=0, weights=None):
    ledger.begin_batch(
        batch_id, start, len(spec),
        input_fingerprint=fingerprint, router_version=version)
    step = start + 1
    for offset, selections in enumerate(spec):
        for expert, dropped in selections:
            ledger.route(
                batch_id, "t%d" % offset, expert, step,
                weight=weights, dropped=dropped)
            step += 1
    return step


class PolicyTests(unittest.TestCase):
    def test_invalid_policies_refused(self):
        for kwargs in ({"num_experts": 1},
                       {"num_experts": 4, "top_k": 0},
                       {"num_experts": 4, "top_k": 5},
                       {"num_experts": 4, "capacity_factor": 0},
                       {"num_experts": 4,
                        "max_expert_share": 0.2},
                       {"num_experts": 4,
                        "min_expert_share": 0.3},
                       {"num_experts": 4,
                        "max_load_imbalance": 0.5},
                       {"num_experts": 4,
                        "max_dropped_share": 1.5},
                       {"num_experts": 4,
                        "max_fully_dropped_share": -0.1},
                       {"num_experts": 4,
                        "require_gate_weights": "yes"}):
            with self.assertRaises(ValueError):
                MoePolicy(**kwargs)

    def test_capacity_formula(self):
        # Mean load 16 assignments / 4 experts = 4, factor
        # 1.25 rounds up to a buffer of 5.
        self.assertEqual(policy().capacity_for(8), 5)
        self.assertEqual(
            policy(capacity_factor=1.0).capacity_for(8), 4)
        self.assertEqual(
            policy(top_k=1, capacity_factor=1.0)
            .capacity_for(8), 2)
        # A huge factor cannot exceed every assignment, and a
        # tiny one still leaves a buffer of one.
        self.assertEqual(
            policy(capacity_factor=100.0).capacity_for(8), 16)
        self.assertEqual(
            policy(capacity_factor=0.01).capacity_for(8), 1)
        with self.assertRaises(ValueError):
            policy().capacity_for(0)

    def test_policy_round_trip_and_fingerprint(self):
        p = policy()
        self.assertEqual(MoePolicy.from_dict(p.to_dict()), p)
        data = p.to_dict()
        data["num_experts"] = 8
        with self.assertRaises(ValueError):
            MoePolicy.from_dict(data)
        data = p.to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            MoePolicy.from_dict(data)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = MoeLedger(policy())

    def test_balanced_batch_seals_with_exact_accounting(self):
        step = fill(self.ledger, "b1", 0, BALANCED)
        decision = self.ledger.seal_batch(
            "b1", step, claimed_dropped=0, claimed_accepted=16,
            claimed_fully_dropped=0,
            claimed_loads={0: 4, 1: 4, 2: 4, 3: 4})
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.accepted, 16)
        self.assertEqual(decision.dropped, 0)
        batch = self.ledger.get("b1")
        self.assertTrue(batch.sealed)
        self.assertEqual(batch.capacity, 5)
        self.assertEqual(batch.accepted_loads, (4, 4, 4, 4))
        self.assertEqual(self.ledger.batches_sealed, 1)

    def test_capacity_factor_enforced_live(self):
        self.ledger.begin_batch("b1", 0, 8)
        for offset in range(5):
            decision = self.ledger.route(
                "b1", "t%d" % offset, 0, 1 + offset)
            self.assertTrue(decision.allowed)
        decision = self.ledger.route("b1", "t5", 0, 6)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "capacity_exceeded")
        self.assertEqual(decision.capacity, 5)
        self.assertEqual(decision.expert_accepted, 5)
        # The overflow is welcome once recorded as dropped.
        decision = self.ledger.route(
            "b1", "t5", 0, 7, dropped=True)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kind, "token_dropped")
        self.assertEqual(decision.dropped, 1)

    def test_dropped_undercount_refused_then_honest_seal(self):
        step = fill(self.ledger, "b1", 0, ONE_DROP)
        decision = self.ledger.seal_batch(
            "b1", step, claimed_dropped=0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind,
                         "dropped_token_miscount")
        self.assertEqual(decision.dropped, 1)
        # A refused seal mutates nothing; the batch stays open.
        self.assertFalse(self.ledger.get("b1").sealed)
        decision = self.ledger.seal_batch(
            "b1", step + 1, claimed_dropped=1,
            claimed_accepted=15)
        self.assertTrue(decision.allowed)

    def test_accepted_and_load_miscounts_refused(self):
        step = fill(self.ledger, "b1", 0, BALANCED)
        decision = self.ledger.seal_batch(
            "b1", step, claimed_accepted=15)
        self.assertEqual(decision.kind,
                         "accepted_token_miscount")
        decision = self.ledger.seal_batch(
            "b1", step + 1,
            claimed_loads={0: 3, 1: 4, 2: 4, 3: 4})
        self.assertEqual(decision.kind, "load_miscount")
        self.assertEqual(decision.expert, 0)
        decision = self.ledger.seal_batch(
            "b1", step + 2, claimed_loads={0: 4, 1: 4})
        self.assertEqual(decision.kind, "load_claim_incomplete")
        # String keys, as JSON records carry them, are accepted.
        decision = self.ledger.seal_batch(
            "b1", step + 3,
            claimed_loads={"0": 4, "1": 4, "2": 4, "3": 4})
        self.assertTrue(decision.allowed)

    def test_unnecessary_drop_refused_unless_declared(self):
        spec = [((0, True), (1, False))] + list(BALANCED[1:])
        step = fill(self.ledger, "b1", 0, spec)
        decision = self.ledger.seal_batch(
            "b1", step, claimed_dropped=1)
        self.assertEqual(decision.kind, "unnecessary_drop")
        ledger = MoeLedger(policy(allow_unnecessary_drops=True))
        step = fill(ledger, "b1", 0, spec)
        self.assertTrue(ledger.seal_batch("b1", step).allowed)

    def test_dropped_share_bound(self):
        spec = [
            ((0, True), (1, False)), ((0, True), (2, False)),
            ((0, True), (3, False)), ((0, False), (1, False)),
            ((0, False), (2, False)), ((0, False), (3, False)),
            ((0, False), (1, False)), ((0, False), (2, False)),
        ]
        step = fill(self.ledger, "b1", 0, spec)
        decision = self.ledger.seal_batch("b1", step)
        self.assertEqual(decision.kind,
                         "dropped_share_exceeded")
        self.assertEqual(decision.dropped, 3)

    def test_fully_dropped_tokens_counted_separately(self):
        ledger = MoeLedger(policy(
            max_dropped_share=0.25,
            max_fully_dropped_share=0.0))
        spec = [
            ((0, True), (1, True)), ((0, False), (1, False)),
            ((0, False), (1, False)), ((0, False), (1, False)),
            ((0, False), (1, False)), ((0, False), (1, False)),
            ((2, False), (3, False)), ((2, False), (3, False)),
        ]
        step = fill(ledger, "b1", 0, spec)
        decision = ledger.seal_batch(
            "b1", step, claimed_fully_dropped=0)
        self.assertEqual(decision.kind,
                         "fully_dropped_miscount")
        self.assertEqual(decision.fully_dropped_tokens, 1)
        decision = ledger.seal_batch(
            "b1", step + 1, claimed_fully_dropped=1)
        self.assertEqual(decision.kind,
                         "fully_dropped_share_exceeded")

    def test_expert_share_and_dead_expert_bounds(self):
        ledger = MoeLedger(policy(
            capacity_factor=3.0, max_expert_share=0.4,
            min_expert_share=None, max_load_imbalance=None))
        spec = [((0, False), (1, False)),
                ((0, False), (2, False)),
                ((0, False), (3, False)),
                ((0, False), (1, False)),
                ((0, False), (2, False)),
                ((0, False), (3, False)),
                ((0, False), (1, False)),
                ((1, False), (3, False))]
        step = fill(ledger, "b1", 0, spec)
        decision = ledger.seal_batch("b1", step)
        self.assertEqual(decision.kind, "expert_share_exceeded")
        self.assertEqual(decision.expert, 0)

        ledger = MoeLedger(policy(
            capacity_factor=3.0, max_expert_share=None,
            max_load_imbalance=None))
        spec = [((0, False), (1, False)),
                ((0, False), (2, False))] * 4
        step = fill(ledger, "b1", 0, spec)
        decision = ledger.seal_batch("b1", step)
        self.assertEqual(decision.kind, "dead_expert")
        self.assertEqual(decision.expert, 3)

    def test_load_imbalance_bound(self):
        ledger = MoeLedger(policy(
            capacity_factor=3.0, max_expert_share=None,
            min_expert_share=None, max_load_imbalance=1.5))
        spec = [((0, False), (1, False)),
                ((0, False), (2, False)),
                ((0, False), (3, False))] * 2 + [
                ((0, False), (1, False)),
                ((0, False), (2, False))]
        step = fill(ledger, "b1", 0, spec)
        decision = ledger.seal_batch("b1", step)
        self.assertEqual(decision.kind,
                         "load_imbalance_exceeded")

    def test_duplicate_topk_unknown_and_token_count(self):
        self.ledger.begin_batch("b1", 0, 2)
        self.ledger.route("b1", "t0", 0, 1)
        decision = self.ledger.route("b1", "t0", 0, 2)
        self.assertEqual(decision.kind, "duplicate_assignment")
        self.ledger.route("b1", "t0", 1, 3)
        decision = self.ledger.route("b1", "t0", 2, 4)
        self.assertEqual(decision.kind, "top_k_exceeded")
        decision = self.ledger.route("b1", "t1", 9, 5)
        self.assertEqual(decision.kind, "unknown_expert")
        self.ledger.route("b1", "t1", 2, 6)
        decision = self.ledger.route("b1", "t2", 3, 7)
        self.assertEqual(decision.kind, "token_count_exceeded")

    def test_incomplete_batch_and_token_refused(self):
        self.ledger.begin_batch("b1", 0, 8)
        self.ledger.route("b1", "t0", 0, 1)
        decision = self.ledger.seal_batch("b1", 2)
        self.assertEqual(decision.kind, "incomplete_batch")

        ledger = MoeLedger(policy())
        ledger.begin_batch("b1", 0, 2)
        ledger.route("b1", "t0", 0, 1)
        ledger.route("b1", "t0", 1, 2)
        ledger.route("b1", "t1", 2, 3)
        decision = ledger.seal_batch("b1", 4)
        self.assertEqual(decision.kind,
                         "incomplete_token_routing")
        self.assertEqual(decision.token_id, "t1")

    def test_gate_weights_required_and_normalised(self):
        ledger = MoeLedger(policy(normalize_gate_weights=True))
        ledger.begin_batch("b1", 0, 8)
        decision = ledger.route("b1", "t0", 0, 1)
        self.assertEqual(decision.kind, "gate_weight_missing")
        step = fill(ledger, "b2", 2, BALANCED, weights=0.9)
        decision = ledger.seal_batch("b2", step)
        self.assertEqual(decision.kind,
                         "gate_weights_not_normalised")
        step = fill(ledger, "b3", 30, BALANCED, weights=0.5)
        self.assertTrue(ledger.seal_batch("b3", step).allowed)

    def test_same_input_must_route_identically(self):
        step = fill(self.ledger, "b1", 0, BALANCED,
                    fingerprint="input-1")
        self.assertTrue(
            self.ledger.seal_batch("b1", step).allowed)
        step = fill(self.ledger, "b2", 20, BALANCED,
                    fingerprint="input-1")
        self.assertTrue(
            self.ledger.seal_batch("b2", step).allowed)
        different = [((0, False), (2, False)),
                     ((1, False), (3, False))] * 4
        step = fill(self.ledger, "b3", 40, different,
                    fingerprint="input-1")
        decision = self.ledger.seal_batch("b3", step)
        self.assertEqual(decision.kind,
                         "nondeterministic_router")
        # A new router version may route the same input anew.
        step = fill(self.ledger, "b4", 60, different,
                    fingerprint="input-1", version=1)
        self.assertTrue(
            self.ledger.seal_batch("b4", step).allowed)

    def test_replay_verified_and_mismatches_named(self):
        step = fill(self.ledger, "b1", 0, ONE_DROP)
        self.ledger.seal_batch("b1", step)
        claimed = [
            {"token_id": "t%d" % offset, "expert": expert,
             "dropped": dropped}
            for offset, selections in enumerate(ONE_DROP)
            for expert, dropped in selections]
        decision = self.ledger.replay_batch(
            "b1", step + 1, claimed, router_version=0)
        self.assertTrue(decision.allowed)
        self.assertEqual(self.ledger.replays_verified, 1)

        swapped = [dict(entry) for entry in claimed]
        swapped[0]["expert"] = 2
        decision = self.ledger.replay_batch(
            "b1", step + 2, swapped)
        self.assertEqual(decision.kind, "replay_mismatch")

        decision = self.ledger.replay_batch(
            "b1", step + 3, claimed[:-1])
        self.assertEqual(decision.kind, "replay_mismatch")
        self.assertIn("omits", decision.message)

        flipped = [dict(entry) for entry in claimed]
        flipped[0]["dropped"] = False
        decision = self.ledger.replay_batch(
            "b1", step + 4, flipped)
        self.assertEqual(decision.kind, "replay_mismatch")

        decision = self.ledger.replay_batch(
            "b1", step + 5, claimed, router_version=2)
        self.assertEqual(
            decision.kind, "replay_router_version_mismatch")

    def test_replay_of_unsealed_batch_refused(self):
        self.ledger.begin_batch("b1", 0, 8)
        decision = self.ledger.replay_batch("b1", 1, [])
        self.assertEqual(decision.kind, "batch_not_sealed")

    def test_batch_conflict_and_route_after_seal(self):
        step = fill(self.ledger, "b1", 0, BALANCED)
        self.ledger.seal_batch("b1", step)
        decision = self.ledger.begin_batch("b1", step + 1, 4)
        self.assertEqual(decision.kind, "batch_conflict")
        decision = self.ledger.route("b1", "t0", 2, step + 2)
        self.assertEqual(decision.kind, "route_after_seal")
        decision = self.ledger.seal_batch("b1", step + 3)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kind, "already_sealed")

    def test_step_clock_only_moves_forward(self):
        self.ledger.begin_batch("b1", 5, 8)
        decision = self.ledger.route("b1", "t0", 0, 4)
        self.assertEqual(decision.kind, "step_regression")

    def test_snapshot_and_decision_dicts(self):
        step = fill(self.ledger, "b1", 0, BALANCED)
        decision = self.ledger.seal_batch("b1", step)
        snapshot = self.ledger.snapshot()
        self.assertEqual(snapshot["batches"][0]["batch_id"],
                         "b1")
        self.assertEqual(
            snapshot["batches"][0]["accepted_loads"],
            [4, 4, 4, 4])
        self.assertTrue(decision.to_dict()["allowed"])


class CheckTests(unittest.TestCase):
    def test_seeded_cases_all_caught_no_false_positives(self):
        result = evaluate_moe()
        self.assertEqual(result["caught"], 19)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 11)
        self.assertEqual(len(seeded_moe_cases()), 30)

    def records(self):
        records = [rec(0, "begin_moe_batch", batch_id="b1",
                       token_count=8,
                       input_fingerprint="input-1")]
        index = 1
        for offset, selections in enumerate(BALANCED):
            for expert, dropped in selections:
                records.append(rec(
                    index, "route_to_expert", batch_id="b1",
                    token_id="t%d" % offset, expert=expert,
                    dropped=dropped))
                index += 1
        records.append(rec(index, "seal_moe_batch",
                           batch_id="b1", claimed_dropped=0,
                           claimed_accepted=16))
        return records

    def test_report_counts_and_summary(self):
        report = check_moe_routing(self.records(), policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.batches_sealed, 1)
        self.assertEqual(report.accepted, 16)
        self.assertEqual(report.dropped, 0)
        self.assertEqual(report.max_expert_share, 0.25)
        self.assertEqual(report.dead_experts, ())
        self.assertIn("verdict: ok", report.summary())
        self.assertTrue(report.to_dict()["ok"])

    def test_action_field_and_nested_args(self):
        records = [
            {"index": 0, "tool": "router",
             "args": {"moe": {"action": "begin_batch",
                              "batch_id": "b1",
                              "token_count": 8}},
             "status": "accepted"},
            {"index": 1, "tool": "router",
             "args": {"action": "route", "batch_id": "b1",
                      "token_id": "t0", "expert": 9},
             "status": "accepted"},
        ]
        report = check_moe_routing(records, policy())
        self.assertFalse(report.ok)
        self.assertEqual(report.kinds(), ["unknown_expert"])

    def test_unrelated_and_rejected_records_skipped(self):
        records = [
            rec(0, "search", query="experts"),
            {"index": 1, "tool": "route_to_expert",
             "args": {"batch_id": "b1", "token_id": "t0",
                      "expert": 9},
             "status": "rejected"},
        ]
        report = check_moe_routing(records, policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.actions_checked, 0)

    def test_invalid_record_named(self):
        records = [rec(0, "route_to_expert", batch_id="b1")]
        report = check_moe_routing(records, policy())
        self.assertEqual(report.kinds(), ["invalid_moe_record"])

    def test_unsealed_and_dead_experts_reported(self):
        records = self.records() + [
            rec(20, "begin_moe_batch", batch_id="b2",
                token_count=8)]
        report = check_moe_routing(records, policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.unsealed_batches, ("b2",))

    def test_contract_form(self):
        contract = moe_contract(policy())
        self.assertTrue(contract.predicate(self.records()))
        bad = self.records() + [
            rec(20, "route_to_expert", batch_id="b1",
                token_id="t0", expert=2)]
        result = contract.predicate(bad)
        self.assertIsInstance(result, str)
        self.assertIn("sealed", result)


class CliTests(unittest.TestCase):
    def write_trace(self, records):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False)
        json.dump(records, handle)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_cli_moe_clean_and_violated(self):
        records = CheckTests().records()
        path = self.write_trace(records)
        self.assertEqual(cli_main([
            "moe", path, "--num-experts", "4", "--top-k", "2",
            "--capacity-factor", "1.25",
            "--max-dropped-share", "0.125", "--json"]), 0)
        bad = records + [
            rec(20, "route_to_expert", batch_id="b1",
                token_id="t0", expert=2)]
        path = self.write_trace(bad)
        self.assertEqual(cli_main([
            "moe", path, "--num-experts", "4", "--top-k", "2",
            "--capacity-factor", "1.25",
            "--max-dropped-share", "0.125"]), 1)


if __name__ == "__main__":
    unittest.main()
