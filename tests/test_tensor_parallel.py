import unittest

from agent_loop_contracts import (
    TensorParallelLedger,
    TensorParallelPolicy,
    all_gather_sequence,
    check_tensor_parallel,
    collective_bytes_per_rank,
    evaluate_tensor_parallel,
    reduce_scatter_shards,
    seeded_tensor_parallel_cases,
    shard_bounds,
    shard_tokens,
    tensor_parallel_contract,
)


def partials(scale=1.0, sequence_length=8, tp_degree=4,
             hidden_dim=2):
    return [
        [[scale * ((rank + 1) * 100 + token * 10 + dim)
          + 0.5 for dim in range(hidden_dim)]
         for token in range(sequence_length)]
        for rank in range(tp_degree)]


class ArithmeticTests(unittest.TestCase):
    def test_shard_tokens(self):
        self.assertEqual(shard_tokens(8, 4), 2)
        self.assertEqual(shard_tokens(12, 4), 3)

    def test_shard_tokens_rejects_uneven(self):
        with self.assertRaises(ValueError):
            shard_tokens(10, 4)

    def test_shard_bounds(self):
        self.assertEqual(shard_bounds(8, 4, 0), (0, 2))
        self.assertEqual(shard_bounds(8, 4, 3), (6, 8))

    def test_shard_bounds_rejects_rank(self):
        with self.assertRaises(ValueError):
            shard_bounds(8, 4, 4)

    def test_reduce_scatter_sums_slices(self):
        shards = reduce_scatter_shards(partials())
        self.assertEqual(len(shards), 4)
        # rank 0, token 0: 100.5 + 200.5 + 300.5 + 400.5
        self.assertEqual(shards[0][0][0], 1002.0)
        # rank 3 owns tokens 6 and 7
        self.assertEqual(shards[3][1][1], 1286.0)

    def test_reduce_scatter_rejects_shape_mismatch(self):
        bad = partials()
        bad[1] = bad[1][:4]
        with self.assertRaises(ValueError):
            reduce_scatter_shards(bad)

    def test_reduce_scatter_rejects_non_finite(self):
        bad = partials()
        bad[0][0][0] = float("inf")
        with self.assertRaises(ValueError):
            reduce_scatter_shards(bad)

    def test_all_gather_rank_order(self):
        shards = reduce_scatter_shards(partials())
        gathered = all_gather_sequence(shards)
        self.assertEqual(len(gathered), 8)
        self.assertEqual(gathered[:2], shards[0])
        self.assertEqual(gathered[6:], shards[3])

    def test_all_gather_rejects_empty(self):
        with self.assertRaises(ValueError):
            all_gather_sequence([])

    def test_collective_bytes(self):
        self.assertEqual(
            collective_bytes_per_rank(
                "reduce_scatter", 8, 2, 4), 24)
        self.assertEqual(
            collective_bytes_per_rank(
                "all_gather", 8, 2, 4), 24)
        self.assertEqual(
            collective_bytes_per_rank(
                "all_reduce", 8, 2, 4), 48)

    def test_collective_bytes_single_rank_is_zero(self):
        self.assertEqual(
            collective_bytes_per_rank(
                "reduce_scatter", 8, 2, 1), 0)

    def test_collective_bytes_rejects_unknown(self):
        with self.assertRaises(ValueError):
            collective_bytes_per_rank("broadcast", 8, 2, 4)


class PolicyTests(unittest.TestCase):
    def test_defaults(self):
        policy = TensorParallelPolicy()
        self.assertEqual(policy.tp_degree, 4)
        self.assertEqual(policy.sequence_length, 8)

    def test_uneven_sequence_rejected(self):
        with self.assertRaises(ValueError):
            TensorParallelPolicy(sequence_length=10)

    def test_bad_degree_rejected(self):
        with self.assertRaises(ValueError):
            TensorParallelPolicy(tp_degree=0)

    def test_round_trip(self):
        policy = TensorParallelPolicy(
            tp_degree=2, require_shard_continuity=True)
        clone = TensorParallelPolicy.from_dict(
            policy.to_dict())
        self.assertEqual(clone, policy)

    def test_unknown_field_rejected(self):
        data = TensorParallelPolicy().to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            TensorParallelPolicy.from_dict(data)

    def test_fingerprint_mismatch_rejected(self):
        data = TensorParallelPolicy().to_dict()
        data["tp_degree"] = 2
        with self.assertRaises(ValueError):
            TensorParallelPolicy.from_dict(data)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = TensorParallelLedger(
            TensorParallelPolicy())
        self.partials = partials()
        self.shards = reduce_scatter_shards(
            self.partials)
        self.gathered = all_gather_sequence(
            self.shards)

    def reduce_scatter(self, at=0, **extra):
        extra.setdefault("contributors", [0, 1, 2, 3])
        return self.ledger.verify_reduce_scatter(
            at, "run", 0, 0, "attn", self.partials,
            **extra)

    def test_clean_block_and_finish(self):
        decision = self.reduce_scatter(
            claimed_shards=self.shards,
            claimed_bytes=24)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.shard_tokens, 2)
        self.assertEqual(decision.bytes_per_rank, 24)
        self.assertEqual(decision.open_blocks, 1)
        decision = self.ledger.verify_all_gather(
            1, "run", 0, 0, "attn", self.shards,
            claimed_gathered=self.gathered)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.completed_blocks, 1)
        decision = self.ledger.verify_finish(
            2, "run", claimed_blocks=1,
            claimed_collectives=2,
            claimed_bytes_total=48)
        self.assertTrue(decision.allowed)
        self.assertTrue(decision.finished)

    def test_all_reduce_named(self):
        decision = self.reduce_scatter(
            claimed_shards=[self.gathered] * 4)
        self.assertFalse(decision.allowed)
        self.assertEqual(
            decision.kind,
            "all_reduce_instead_of_reduce_scatter")

    def test_own_partial_only_named(self):
        decision = self.reduce_scatter(
            claimed_shards=[
                self.partials[rank][rank * 2:
                                    rank * 2 + 2]
                for rank in range(4)])
        self.assertEqual(decision.kind,
                         "own_partial_only")

    def test_mean_named(self):
        decision = self.reduce_scatter(
            claimed_shards=[
                [[value / 4 for value in row]
                 for row in shard]
                for shard in self.shards])
        self.assertEqual(decision.kind,
                         "mean_instead_of_sum")

    def test_wrong_slice_named(self):
        decision = self.reduce_scatter(
            claimed_shards=[self.shards[1],
                            self.shards[0],
                            self.shards[2],
                            self.shards[3]])
        self.assertEqual(decision.kind,
                         "wrong_shard_slice")

    def test_missing_contribution_named(self):
        claimed = [
            [[self.shards[rank][offset][dim]
              - self.partials[2][rank * 2 + offset][dim]
              for dim in range(2)]
             for offset in range(2)]
            for rank in range(4)]
        decision = self.reduce_scatter(
            claimed_shards=claimed)
        self.assertEqual(
            decision.kind,
            "missing_rank_contribution")

    def test_double_counted_named(self):
        claimed = [
            [[self.shards[rank][offset][dim]
              + self.partials[0][rank * 2 + offset][dim]
              for dim in range(2)]
             for offset in range(2)]
            for rank in range(4)]
        decision = self.reduce_scatter(
            claimed_shards=claimed)
        self.assertEqual(decision.kind,
                         "double_counted_rank")

    def test_rejection_does_not_open_block(self):
        self.reduce_scatter(claimed_bytes=48)
        decision = self.ledger.verify_all_gather(
            1, "run", 0, 0, "attn", self.shards)
        self.assertEqual(
            decision.kind,
            "all_gather_without_reduce_scatter")

    def test_audit_does_not_mutate(self):
        decision = self.ledger.audit_reduce_scatter(
            0, "run", 0, 0, "attn", self.partials,
            contributors=[0, 1, 2, 3])
        self.assertTrue(decision.allowed)
        decision = self.reduce_scatter(at=1)
        self.assertTrue(decision.allowed)

    def test_step_regression_refused(self):
        self.reduce_scatter(at=5)
        decision = self.ledger.verify_all_gather(
            4, "run", 0, 0, "attn", self.shards)
        self.assertEqual(decision.kind,
                         "step_regression")

    def test_contributors_required_by_default(self):
        decision = self.ledger.verify_reduce_scatter(
            0, "run", 0, 0, "attn", self.partials)
        self.assertEqual(decision.kind,
                         "missing_contributors")

    def test_contributors_optional_when_declared(self):
        ledger = TensorParallelLedger(
            TensorParallelPolicy(
                require_contributors=False))
        decision = ledger.verify_reduce_scatter(
            0, "run", 0, 0, "attn", self.partials)
        self.assertTrue(decision.allowed)

    def test_duplicate_block_refused(self):
        self.reduce_scatter()
        decision = self.reduce_scatter(at=1)
        self.assertEqual(decision.kind,
                         "block_already_reduced")

    def test_reversed_gather_named(self):
        self.reduce_scatter()
        decision = self.ledger.verify_all_gather(
            1, "run", 0, 0, "attn", self.shards,
            claimed_gathered=all_gather_sequence(
                list(reversed(self.shards))))
        self.assertEqual(decision.kind,
                         "reversed_rank_order")

    def test_rotated_gather_named(self):
        self.reduce_scatter()
        decision = self.ledger.verify_all_gather(
            1, "run", 0, 0, "attn", self.shards,
            claimed_gathered=all_gather_sequence(
                self.shards[2:] + self.shards[:2]))
        self.assertEqual(decision.kind,
                         "rotated_rank_order")

    def test_duplicated_shard_named(self):
        self.reduce_scatter()
        decision = self.ledger.verify_all_gather(
            1, "run", 0, 0, "attn", self.shards,
            claimed_gathered=all_gather_sequence(
                [self.shards[0], self.shards[1],
                 self.shards[1], self.shards[3]]))
        self.assertEqual(
            decision.kind,
            "duplicated_shard_in_gather")

    def test_finish_with_open_block_refused(self):
        self.reduce_scatter()
        decision = self.ledger.verify_finish(1, "run")
        self.assertEqual(decision.kind,
                         "finish_with_open_block")

    def test_open_block_finish_when_declared(self):
        ledger = TensorParallelLedger(
            TensorParallelPolicy(
                allow_open_block_at_finish=True))
        ledger.verify_reduce_scatter(
            0, "run", 0, 0, "attn", self.partials,
            contributors=[0, 1, 2, 3])
        decision = ledger.verify_finish(1, "run")
        self.assertTrue(decision.allowed)

    def test_continuity_off_allows_transform(self):
        self.reduce_scatter()
        transformed = [
            [[value + 1 for value in row]
             for row in shard]
            for shard in self.shards]
        decision = self.ledger.verify_all_gather(
            1, "run", 0, 0, "attn", transformed)
        self.assertTrue(decision.allowed)

    def test_continuity_on_refuses_transform(self):
        ledger = TensorParallelLedger(
            TensorParallelPolicy(
                require_shard_continuity=True))
        ledger.verify_reduce_scatter(
            0, "run", 0, 0, "attn", self.partials,
            contributors=[0, 1, 2, 3])
        transformed = [
            [[value + 1 for value in row]
             for row in shard]
            for shard in self.shards]
        decision = ledger.verify_all_gather(
            1, "run", 0, 0, "attn", transformed)
        self.assertEqual(
            decision.kind,
            "shard_changed_since_reduce_scatter")

    def test_decision_serialises(self):
        decision = self.reduce_scatter()
        data = decision.to_dict()
        self.assertTrue(data["allowed"])
        self.assertEqual(data["collective"],
                         "reduce_scatter")


class TraceTests(unittest.TestCase):
    def records(self):
        shards = reduce_scatter_shards(partials())
        return [
            {"tool": "tp_reduce_scatter",
             "args": {"at": 0, "run_id": "run",
                      "step": 0, "layer": 0,
                      "block": "attn",
                      "partials": partials(),
                      "contributors": [0, 1, 2, 3],
                      "claimed_shards": shards}},
            {"tool": "tp_all_gather",
             "args": {"at": 1, "run_id": "run",
                      "step": 0, "layer": 0,
                      "block": "attn",
                      "shards": shards,
                      "claimed_gathered":
                          all_gather_sequence(shards)}},
            {"tool": "tp_finish",
             "args": {"at": 2, "run_id": "run",
                      "claimed_blocks": 1}},
        ]

    def test_clean_trace(self):
        report = check_tensor_parallel(
            self.records(), TensorParallelPolicy())
        self.assertTrue(report.ok)
        self.assertEqual(report.completed_blocks, 1)
        self.assertEqual(report.finished_runs, 1)
        self.assertIn("verdict: ok", report.summary())

    def test_nested_args_and_action(self):
        records = self.records()
        for record in records:
            args = record.pop("args")
            action = {"tp_reduce_scatter":
                      "reduce_scatter",
                      "tp_all_gather": "all_gather",
                      "tp_finish": "finish"}[
                          record.pop("tool")]
            record["args"] = {
                "action": action,
                "tensor_parallel": args}
        report = check_tensor_parallel(
            records, TensorParallelPolicy())
        self.assertTrue(report.ok)

    def test_unrelated_records_skipped(self):
        records = [{"tool": "search", "args": {}}] \
            + self.records()
        report = check_tensor_parallel(
            records, TensorParallelPolicy())
        self.assertTrue(report.ok)
        self.assertEqual(report.records_checked, 3)

    def test_contract_predicate(self):
        contract = tensor_parallel_contract(
            TensorParallelPolicy())
        self.assertTrue(
            contract.predicate(self.records()) is True)
        broken = self.records()
        broken[0]["args"]["claimed_bytes"] = 48
        verdict = contract.predicate(broken)
        self.assertIn("all_reduce_bytes_claimed",
                      verdict)

    def test_report_serialises(self):
        report = check_tensor_parallel(
            self.records(), TensorParallelPolicy())
        data = report.to_dict()
        self.assertTrue(data["ok"])
        self.assertEqual(data["reduce_scatters"], 1)
        self.assertEqual(data["all_gathers"], 1)


class SeededTests(unittest.TestCase):
    def test_seeded_exact_counts(self):
        result = evaluate_tensor_parallel()
        self.assertEqual(result["caught"], 48)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["kind_matched"], 48)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 12)

    def test_seeded_case_mix(self):
        cases = seeded_tensor_parallel_cases()
        planted = [case for case in cases
                   if case["planted"]]
        clean = [case for case in cases
                 if not case["planted"]]
        self.assertEqual(len(planted), 48)
        self.assertEqual(len(clean), 12)
        names = [case["name"] for case in cases]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
