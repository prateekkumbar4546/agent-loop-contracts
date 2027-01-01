import json
import os
import tempfile
import unittest

from agent_loop_contracts import (
    PagedKvLedger,
    PagedKvPolicy,
    blocks_for_tokens,
    check_paged_kv,
    evaluate_paged_kv,
    internal_fragmentation,
    paged_kv_contract,
    seeded_paged_kv_cases,
)
from agent_loop_contracts.cli import main as cli_main


def policy(**overrides):
    kwargs = {"block_size_tokens": 16, "num_blocks": 8}
    kwargs.update(overrides)
    return PagedKvPolicy(**kwargs)


def opened(**overrides):
    ledger = PagedKvLedger(policy(**overrides))
    ledger.verify_open(0, "a", 20, [0, 1])
    return ledger


def forked(**overrides):
    ledger = opened(**overrides)
    ledger.verify_fork(1, "a", "b")
    return ledger


class TestPolicy(unittest.TestCase):
    def test_policy_requires_block_size(self):
        with self.assertRaises(ValueError):
            PagedKvPolicy(block_size_tokens=0, num_blocks=8)

    def test_policy_requires_pool(self):
        with self.assertRaises(ValueError):
            PagedKvPolicy(block_size_tokens=16, num_blocks=0)

    def test_policy_reserve_must_leave_a_block(self):
        with self.assertRaises(ValueError):
            policy(reserve_blocks=8)

    def test_policy_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            policy(allocation_mode="random")

    def test_policy_round_trips(self):
        original = policy(reserve_blocks=2,
                          allocation_mode="lowest_first")
        restored = PagedKvPolicy.from_dict(original.to_dict())
        self.assertEqual(restored, original)

    def test_policy_rejects_unknown_field(self):
        data = policy().to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            PagedKvPolicy.from_dict(data)

    def test_policy_fingerprint_checked(self):
        data = policy().to_dict()
        data["num_blocks"] = 9
        with self.assertRaises(ValueError):
            PagedKvPolicy.from_dict(data)


class TestArithmetic(unittest.TestCase):
    def test_blocks_round_up(self):
        self.assertEqual(blocks_for_tokens(0, 16), 0)
        self.assertEqual(blocks_for_tokens(16, 16), 1)
        self.assertEqual(blocks_for_tokens(17, 16), 2)

    def test_fragmentation_is_spare_slots(self):
        self.assertEqual(internal_fragmentation(20, 16), 12)
        self.assertEqual(internal_fragmentation(32, 16), 0)


class TestLedger(unittest.TestCase):
    def test_happy_path_fork_copy_drain_close(self):
        ledger = forked()
        decision = ledger.verify_append(
            2, "b", 1, [], copy_block_id=2)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.copied_block, 2)
        self.assertEqual(decision.block_table, (0, 2))
        self.assertEqual(decision.shared_blocks, 1)
        ledger.verify_finish(3, "a")
        ledger.verify_finish(4, "b")
        decision = ledger.verify_close(5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.free_blocks, 8)

    def test_table_one_block_short_refused(self):
        ledger = PagedKvLedger(policy())
        decision = ledger.verify_open(0, "a", 20, [0])
        self.assertEqual(decision.kind,
                         "block_count_mismatch")

    def test_live_block_handed_out_again_refused(self):
        decision = opened().verify_open(1, "b", 16, [1])
        self.assertEqual(decision.kind,
                         "block_already_allocated")

    def test_block_outside_pool_refused(self):
        ledger = PagedKvLedger(policy())
        decision = ledger.verify_open(0, "a", 16, [8])
        self.assertEqual(decision.kind, "block_out_of_pool")

    def test_admission_into_reserve_refused(self):
        ledger = PagedKvLedger(policy(reserve_blocks=2))
        decision = ledger.verify_open(
            0, "a", 112, [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(decision.kind, "reserve_breached")

    def test_append_may_spend_reserve(self):
        ledger = PagedKvLedger(policy(reserve_blocks=2))
        ledger.verify_open(0, "a", 96, [0, 1, 2, 3, 4, 5])
        decision = ledger.verify_append(
            1, "a", 17, [6, 7], claimed_free_blocks=0)
        self.assertTrue(decision.allowed)

    def test_append_into_reserve_can_be_refused(self):
        ledger = PagedKvLedger(policy(
            reserve_blocks=2,
            allow_append_into_reserve=False))
        ledger.verify_open(0, "a", 96, [0, 1, 2, 3, 4, 5])
        decision = ledger.verify_append(1, "a", 1, [6])
        self.assertEqual(decision.kind, "reserve_breached")

    def test_shared_block_written_in_place_refused(self):
        decision = forked().verify_append(2, "b", 1, [])
        self.assertEqual(decision.kind,
                         "shared_block_written")

    def test_append_past_shared_full_block_needs_no_copy(self):
        ledger = PagedKvLedger(policy())
        ledger.verify_open(0, "a", 32, [0, 1])
        ledger.verify_fork(1, "a", "b")
        decision = ledger.verify_append(2, "b", 1, [2])
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.block_table, (0, 1, 2))

    def test_copy_without_sharing_refused(self):
        decision = opened().verify_append(
            1, "a", 1, [], copy_block_id=2)
        self.assertEqual(decision.kind,
                         "copy_without_sharing")

    def test_copy_on_write_releases_old_reference(self):
        ledger = forked()
        ledger.verify_append(2, "b", 1, [], copy_block_id=2)
        decision = ledger.verify_snapshot(
            3, claimed_refcounts={"0": 2, "1": 1, "2": 1},
            claimed_shared_blocks=1)
        self.assertTrue(decision.allowed)

    def test_fork_claims_recompute(self):
        decision = opened().verify_fork(
            1, "a", "b", claimed_block_table=[0, 2])
        self.assertEqual(
            decision.kind, "claimed_block_table_mismatch")

    def test_truncate_frees_suffix_for_reuse(self):
        ledger = PagedKvLedger(policy())
        ledger.verify_open(0, "a", 40, [0, 1, 2])
        decision = ledger.verify_truncate(
            1, "a", 16, claimed_freed_blocks=[1, 2])
        self.assertTrue(decision.allowed)
        decision = ledger.verify_open(2, "b", 16, [1])
        self.assertTrue(decision.allowed)

    def test_truncate_that_grows_refused(self):
        decision = opened().verify_truncate(1, "a", 24)
        self.assertEqual(decision.kind,
                         "truncate_not_shorter")

    def test_shared_block_survives_one_finish(self):
        ledger = forked()
        decision = ledger.verify_finish(
            2, "a", claimed_free_blocks=6)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.allocated_blocks, 2)

    def test_finish_twice_refused(self):
        ledger = opened()
        ledger.verify_finish(1, "a")
        decision = ledger.verify_finish(2, "a")
        self.assertEqual(decision.kind, "sequence_finished")

    def test_finished_id_cannot_be_reused(self):
        ledger = opened()
        ledger.verify_finish(1, "a")
        decision = ledger.verify_open(2, "a", 16, [0])
        self.assertEqual(decision.kind,
                         "sequence_id_reused")

    def test_snapshot_claims_recompute(self):
        decision = opened().verify_snapshot(
            1, claimed_allocated_blocks=2,
            claimed_free_blocks=6,
            claimed_utilisation=0.25,
            claimed_fragmentation_tokens=12)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.fragmentation_tokens, 12)

    def test_snapshot_free_count_inflated_refused(self):
        decision = opened().verify_snapshot(
            1, claimed_free_blocks=8)
        self.assertEqual(decision.kind,
                         "claimed_free_mismatch")

    def test_close_with_live_sequence_refused(self):
        decision = opened().verify_close(1)
        self.assertEqual(decision.kind,
                         "close_with_live_sequences")

    def test_record_after_close_refused(self):
        ledger = opened()
        ledger.verify_finish(1, "a")
        ledger.verify_close(2)
        decision = ledger.verify_open(3, "b", 16, [0])
        self.assertEqual(decision.kind, "pool_closed")

    def test_lowest_first_allocation_enforced(self):
        ledger = PagedKvLedger(
            policy(allocation_mode="lowest_first"))
        decision = ledger.verify_open(0, "a", 16, [3])
        self.assertEqual(decision.kind,
                         "allocation_not_lowest_first")

    def test_lowest_first_copy_and_append(self):
        ledger = forked(allocation_mode="lowest_first")
        decision = ledger.verify_append(
            2, "b", 13, [3], copy_block_id=2)
        self.assertTrue(decision.allowed, decision.message)

    def test_sequence_capacity_enforced(self):
        decision = opened(max_sequences=1).verify_open(
            1, "b", 16, [2])
        self.assertEqual(decision.kind,
                         "sequence_capacity_exceeded")

    def test_audit_does_not_mutate(self):
        ledger = forked()
        decision = ledger.audit_append(
            2, "b", 1, [], copy_block_id=2)
        self.assertTrue(decision.allowed)
        decision = ledger.verify_append(
            2, "b", 1, [], copy_block_id=2)
        self.assertTrue(decision.allowed)

    def test_step_regression_refused(self):
        decision = opened().verify_append(0, "a", 1, [])
        self.assertTrue(decision.allowed)
        ledger = opened()
        ledger.verify_append(5, "a", 1, [])
        decision = ledger.verify_append(4, "a", 1, [])
        self.assertEqual(decision.kind, "step_regression")

    def test_empty_sequence(self):
        ledger = PagedKvLedger(policy())
        decision = ledger.verify_open(0, "a", 0, [])
        self.assertTrue(decision.allowed)
        decision = ledger.verify_append(1, "a", 1, [0])
        self.assertTrue(decision.allowed)


class TestRecordsAndSeeded(unittest.TestCase):
    def test_check_records_ok(self):
        cases = seeded_paged_kv_cases()
        clean = [c for c in cases if not c["planted"]][0]
        report = check_paged_kv(clean["records"],
                                clean["policy"])
        self.assertTrue(report.ok)
        self.assertTrue(report.closed)

    def test_check_flat_action_records(self):
        records = [
            {"tool": "step", "args": {
                "action": "open", "at": 0,
                "sequence_id": "a", "tokens": 16,
                "block_ids": [0]}},
            {"tool": "step", "args": {
                "action": "finish", "at": 1,
                "sequence_id": "a"}},
            {"tool": "step", "args": {
                "action": "close", "at": 2}},
        ]
        report = check_paged_kv(records, policy())
        self.assertTrue(report.ok, report.summary())

    def test_contract_names_the_break(self):
        contract = paged_kv_contract(policy())
        records = [
            {"tool": "kv_open",
             "args": {"at": 0, "sequence_id": "a",
                      "tokens": 20, "block_ids": [0, 1]}},
            {"tool": "kv_fork",
             "args": {"at": 1, "parent_id": "a",
                      "child_id": "b"}},
            {"tool": "kv_append",
             "args": {"at": 2, "sequence_id": "b",
                      "added_tokens": 1, "block_ids": []}},
        ]
        result = contract.predicate(records)
        self.assertIn("shared_block_written", result)

    def test_seeded_cases_all_caught(self):
        result = evaluate_paged_kv()
        self.assertEqual(result["caught"], 33)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 10)

    def test_seeded_kinds_match(self):
        for case in seeded_paged_kv_cases():
            if not case["planted"]:
                continue
            report = check_paged_kv(case["records"],
                                    case["policy"])
            self.assertIn(case["kind"], report.kinds(),
                          case["name"])


class TestCli(unittest.TestCase):
    def test_cli_grades_trace(self):
        records = [
            {"tool": "kv_open",
             "args": {"at": 0, "sequence_id": "a",
                      "tokens": 16, "block_ids": [0]}},
            {"tool": "kv_finish",
             "args": {"at": 1, "sequence_id": "a"}},
            {"tool": "kv_close", "args": {"at": 2}},
        ]
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False) as fh:
            json.dump({"records": records}, fh)
            path = fh.name
        try:
            code = cli_main([
                "paged-kv", path,
                "--block-size-tokens", "16",
                "--num-blocks", "8"])
        finally:
            os.unlink(path)
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
