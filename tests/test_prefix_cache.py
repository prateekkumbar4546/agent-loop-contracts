import unittest

from agent_loop_contracts import (
    PrefixCacheLedger,
    PrefixCachePolicy,
    check_prefix_cache,
    evaluate_prefix_cache,
    prefix_cache_contract,
    seeded_prefix_cache_cases,
)
from agent_loop_contracts.cli import main as cli_main


def policy(**overrides):
    values = {"capacity_blocks": 100, "tenant_quota_blocks": 60,
              "guaranteed_blocks": 20, "max_pinned_share": 0.3,
              "max_wait_steps": 2, "tokens_per_block": 16}
    values.update(overrides)
    return PrefixCachePolicy(**values)


def rec(index, tool, **args):
    return {"index": index, "tool": tool, "args": args,
            "status": "accepted"}


class PolicyTests(unittest.TestCase):
    def test_quota_is_tighter_of_absolute_and_share(self):
        p = policy(tenant_quota_blocks=80, max_tenant_share=0.5)
        self.assertEqual(p.tenant_quota, 50)

    def test_pinned_cap_from_share(self):
        self.assertEqual(policy().pinned_cap, 30)

    def test_invalid_policies_refused(self):
        for kwargs in ({"capacity_blocks": 0},
                       {"capacity_blocks": 100,
                        "guaranteed_blocks": 101},
                       {"capacity_blocks": 100,
                        "tenant_quota_blocks": 10,
                        "guaranteed_blocks": 20},
                       {"capacity_blocks": 100,
                        "max_tenant_share": 1.5},
                       {"capacity_blocks": 3,
                        "max_tenant_share": 0.1},
                       {"capacity_blocks": 100,
                        "tokens_per_block": 0}):
            with self.assertRaises(ValueError):
                PrefixCachePolicy(**kwargs)

    def test_policy_round_trip_and_fingerprint(self):
        p = policy()
        self.assertEqual(PrefixCachePolicy.from_dict(p.to_dict()), p)
        data = p.to_dict()
        data["capacity_blocks"] = 200
        with self.assertRaises(ValueError):
            PrefixCachePolicy.from_dict(data)
        data = p.to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            PrefixCachePolicy.from_dict(data)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = PrefixCacheLedger(policy())

    def test_admit_within_quota_and_capacity(self):
        d = self.ledger.admit("a", "p1", 60, 0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.free_blocks, 40)
        self.assertEqual(d.tenant_blocks, 60)

    def test_tenant_quota_refused_even_with_free_space(self):
        d = self.ledger.admit("a", "p1", 61, 0)
        self.assertFalse(d.allowed)
        self.assertEqual(d.kind, "tenant_quota_exceeded")
        self.assertEqual(self.ledger.resident_blocks, 0)

    def test_capacity_refusal_records_wait(self):
        self.ledger.admit("a", "p1", 60, 0)
        d = self.ledger.admit("b", "p2", 50, 1)
        self.assertEqual(d.kind, "capacity_exceeded")
        self.assertEqual(d.waiting_tenants, ("b",))
        self.assertEqual(self.ledger.waiting()["b"]["since_step"], 1)

    def test_readmit_same_prefix_is_touch_not_copy(self):
        self.ledger.admit("a", "p1", 20, 0)
        d = self.ledger.admit("a", "p1", 20, 3)
        self.assertTrue(d.allowed)
        self.assertEqual(d.kind, "already_resident")
        self.assertEqual(self.ledger.resident_blocks, 20)
        self.assertEqual(self.ledger.get("p1").last_used_step, 3)

    def test_prefix_conflict_refused(self):
        self.ledger.admit("a", "p1", 20, 0)
        d = self.ledger.admit("b", "p1", 20, 1)
        self.assertEqual(d.kind, "prefix_conflict")

    def test_pinned_cap_refused(self):
        d = self.ledger.admit("a", "sys", 31, 0, pinned=True)
        self.assertEqual(d.kind, "pinned_cap_exceeded")

    def test_evict_pinned_refused_then_unpin_allows(self):
        self.ledger.admit("a", "sys", 20, 0, pinned=True)
        d = self.ledger.evict("sys", 1, tenant="b")
        self.assertEqual(d.kind, "evict_pinned_prefix")
        self.assertTrue(self.ledger.unpin("sys", 2, tenant="a").allowed)
        self.assertTrue(self.ledger.evict("sys", 3, tenant="a").allowed)

    def test_evict_in_flight_refused_until_use_ends(self):
        self.ledger.admit("a", "p1", 20, 0)
        self.ledger.begin_use("p1", 1, tenant="b")
        self.ledger.begin_use("p1", 1, tenant="c")
        self.assertEqual(
            self.ledger.evict("p1", 2, tenant="a").kind,
            "evict_in_flight_prefix")
        self.ledger.end_use("p1", 3, tenant="b")
        self.assertFalse(self.ledger.evict("p1", 4, tenant="a").allowed)
        self.ledger.end_use("p1", 5, tenant="c")
        self.assertTrue(self.ledger.evict("p1", 6, tenant="a").allowed)

    def test_evict_below_guarantee_refused_owner_exempt(self):
        self.ledger.admit("a", "p1", 20, 0)
        self.assertEqual(
            self.ledger.evict("p1", 1, tenant="b").kind,
            "evict_below_guarantee")
        self.assertTrue(self.ledger.evict("p1", 2, tenant="a").allowed)

    def test_evict_down_to_guarantee_exactly(self):
        self.ledger.admit("a", "p1", 20, 0)
        self.ledger.admit("a", "p2", 20, 0)
        self.assertTrue(self.ledger.evict("p2", 1, tenant="b").allowed)
        self.assertEqual(self.ledger.tenant_blocks("a"), 20)

    def test_plan_eviction_own_lru_first(self):
        ledger = PrefixCacheLedger(policy(guaranteed_blocks=0))
        ledger.admit("a", "a-old", 20, 0)
        ledger.admit("a", "a-new", 20, 1)
        ledger.admit("b", "b-old", 20, 2)
        self.assertEqual(ledger.plan_eviction("a", 20), ("a-old",))
        self.assertEqual(ledger.resident_blocks, 60)

    def test_plan_eviction_furthest_above_floor_first(self):
        ledger = PrefixCacheLedger(policy())
        ledger.admit("a", "a1", 20, 0)
        ledger.admit("b", "b1", 20, 1)
        ledger.admit("a", "a2", 20, 2)
        ledger.admit("b", "b2", 20, 3)
        ledger.admit("b", "b3", 20, 4)
        # b sits 40 above its floor, a only 20, so b goes first
        # even though a1 is older.
        self.assertEqual(ledger.plan_eviction("c", 20), ("b1",))

    def test_plan_never_includes_pinned_or_in_flight(self):
        ledger = PrefixCacheLedger(policy(guaranteed_blocks=0))
        ledger.admit("a", "sys", 20, 0, pinned=True)
        ledger.admit("a", "busy", 20, 0)
        ledger.admit("a", "idle", 20, 0)
        ledger.begin_use("busy", 1, tenant="a")
        self.assertEqual(ledger.plan_eviction("b", 60), ("idle",))

    def test_admit_with_eviction_is_atomic(self):
        ledger = PrefixCacheLedger(policy())
        ledger.admit("a", "a1", 20, 0)
        ledger.admit("a", "a2", 20, 1)
        ledger.admit("b", "b1", 40, 2)
        d = ledger.admit("c", "c1", 40, 3, evict=True)
        self.assertTrue(d.allowed)
        self.assertEqual(d.evicted, ("a1",))
        self.assertEqual(ledger.resident_blocks, 100)
        self.assertIsNone(ledger.get("a1"))

    def test_admit_with_eviction_refused_when_protected(self):
        ledger = PrefixCacheLedger(policy())
        ledger.admit("a", "sys", 30, 0, pinned=True)
        ledger.admit("b", "b1", 60, 1)
        d = ledger.admit("c", "c1", 40, 2, evict=True)
        self.assertFalse(d.allowed)
        self.assertEqual(d.kind, "capacity_exceeded")
        self.assertIsNotNone(ledger.get("b1"))

    def test_cross_tenant_reuse_credit(self):
        self.ledger.admit("a", "p1", 20, 0)
        d = self.ledger.reuse("b", "p1", 1, 320, claimed_credit=320)
        self.assertTrue(d.allowed)
        self.assertEqual(d.credit_tokens, 320)
        self.assertEqual(self.ledger.credit_of("a"), 320)
        self.assertEqual(self.ledger.saved_of("b"), 320)

    def test_self_reuse_earns_no_credit(self):
        self.ledger.admit("a", "p1", 20, 0)
        d = self.ledger.reuse("a", "p1", 1, 320)
        self.assertEqual(d.credit_tokens, 0)
        self.assertEqual(self.ledger.credit_of("a"), 0)
        self.assertEqual(self.ledger.saved_of("a"), 320)

    def test_credit_mismatch_refused_whole(self):
        self.ledger.admit("a", "p1", 20, 0)
        d = self.ledger.reuse("b", "p1", 1, 100, claimed_credit=200)
        self.assertEqual(d.kind, "reuse_credit_mismatch")
        self.assertEqual(self.ledger.credit_of("a"), 0)
        self.assertEqual(self.ledger.reuse_hits, 0)

    def test_reuse_exceeds_prefix_size(self):
        self.ledger.admit("a", "p1", 2, 0)
        d = self.ledger.reuse("b", "p1", 1, 33)
        self.assertEqual(d.kind, "reuse_exceeds_prefix")

    def test_reuse_of_evicted_prefix(self):
        self.ledger.admit("a", "p1", 20, 0)
        self.ledger.evict("p1", 1, tenant="a")
        d = self.ledger.reuse("b", "p1", 2, 100)
        self.assertEqual(d.kind, "reuse_of_evicted_prefix")

    def test_starvation_bound_blocks_space_consumers(self):
        ledger = PrefixCacheLedger(policy())
        ledger.admit("a", "p1", 60, 0)
        ledger.admit("b", "p2", 50, 1)
        self.assertTrue(ledger.admit("c", "p3", 20, 2).allowed)
        d = ledger.admit("d", "p4", 20, 5)
        self.assertEqual(d.kind, "starvation_bound_exceeded")

    def test_starvation_allows_admission_leaving_room(self):
        ledger = PrefixCacheLedger(policy())
        ledger.admit("a", "p1", 40, 0)
        ledger.admit("a", "p2", 20, 0)
        ledger.admit("b", "p3", 50, 1)
        ledger.evict("p2", 2, tenant="a")
        # 60 blocks free, b needs 50, so c taking 10 still
        # leaves b its space even past the wait bound.
        d = ledger.admit("c", "p4", 10, 5)
        self.assertTrue(d.allowed)

    def test_waiter_admitted_clears_wait(self):
        ledger = PrefixCacheLedger(policy())
        ledger.admit("a", "p1", 60, 0)
        ledger.admit("b", "p2", 50, 1)
        ledger.evict("p1", 2, tenant="a")
        d = ledger.admit("b", "p2", 50, 3)
        self.assertTrue(d.allowed)
        self.assertEqual(ledger.waiting(), {})

    def test_cancel_wait_releases_starvation_block(self):
        ledger = PrefixCacheLedger(policy())
        ledger.admit("a", "p1", 60, 0)
        ledger.admit("b", "p2", 50, 1)
        ledger.admit("c", "p3", 20, 2)
        self.assertTrue(ledger.cancel_wait("b", 3).allowed)
        self.assertTrue(ledger.admit("d", "p4", 20, 5).allowed)

    def test_step_regression_refused(self):
        self.ledger.admit("a", "p1", 20, 5)
        d = self.ledger.evict("p1", 4, tenant="a")
        self.assertEqual(d.kind, "step_regression")
        self.assertIsNotNone(self.ledger.get("p1"))

    def test_pin_other_tenant_refused(self):
        self.ledger.admit("a", "p1", 20, 0)
        self.assertEqual(
            self.ledger.pin("p1", 1, tenant="b").kind,
            "tenant_mismatch")

    def test_use_underflow_refused(self):
        self.ledger.admit("a", "p1", 20, 0)
        self.assertEqual(
            self.ledger.end_use("p1", 1, tenant="a").kind,
            "use_underflow")

    def test_snapshot_accounts_for_every_block(self):
        self.ledger.admit("a", "p1", 20, 0, pinned=True)
        self.ledger.admit("b", "p2", 40, 1)
        snap = self.ledger.snapshot()
        self.assertEqual(snap["resident_blocks"]
                         + snap["free_blocks"], 100)
        self.assertEqual(snap["pinned_blocks"], 20)
        self.assertEqual(snap["tenant_blocks"],
                         {"a": 20, "b": 40})


class GradingTests(unittest.TestCase):
    def test_check_clean_trace(self):
        report = check_prefix_cache([
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=60),
            rec(1, "reuse_prefix", tenant="b", prefix_id="p1",
                tokens=320, claimed_credit=320),
        ], policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.tenant_credit, {"a": 320})
        self.assertEqual(report.final_resident_blocks, 60)

    def test_check_names_each_failure(self):
        report = check_prefix_cache([
            rec(0, "admit_prefix", tenant="a", prefix_id="sys",
                blocks=20, pinned=True),
            rec(1, "evict_prefix", tenant="b", prefix_id="sys"),
            rec(2, "admit_prefix", tenant="b", prefix_id="big",
                blocks=70),
        ], policy())
        self.assertFalse(report.ok)
        self.assertEqual(report.kinds(),
                         ["evict_pinned_prefix",
                          "tenant_quota_exceeded"])

    def test_nested_args_and_action_field(self):
        report = check_prefix_cache([
            {"index": 0, "tool": "cache",
             "args": {"prefix_cache": {
                 "action": "admit", "tenant": "a",
                 "prefix_id": "p1", "blocks": 20}},
             "status": "accepted"},
        ], policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.admitted, 1)

    def test_invalid_record_is_a_finding(self):
        report = check_prefix_cache([
            rec(0, "admit_prefix", tenant="a", prefix_id="p1"),
        ], policy())
        self.assertEqual(report.kinds(),
                         ["invalid_prefix_cache_record"])

    def test_unrelated_records_ignored(self):
        report = check_prefix_cache([
            rec(0, "search", query="prefix cache"),
            rec(1, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
        ], policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.actions_checked, 1)

    def test_contract_form(self):
        contract = prefix_cache_contract(policy())
        clean = [rec(0, "admit_prefix", tenant="a",
                     prefix_id="p1", blocks=20)]
        dirty = [rec(0, "admit_prefix", tenant="a",
                     prefix_id="p1", blocks=70)]
        self.assertTrue(contract.predicate(clean))
        self.assertIn("quota", contract.predicate(dirty))

    def test_seeded_cases(self):
        result = evaluate_prefix_cache()
        self.assertEqual(result["caught"], 15)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 10)
        self.assertEqual(len(seeded_prefix_cache_cases()), 25)

    def test_report_summary_and_dict(self):
        report = check_prefix_cache([
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20)], policy())
        self.assertIn("verdict: ok", report.summary())
        self.assertEqual(report.to_dict()["capacity_blocks"], 100)


class CliTests(unittest.TestCase):
    def test_cli_prefix_cache(self):
        import json
        import tempfile
        import os
        trace = {"records": [
            rec(0, "admit_prefix", tenant="a", prefix_id="sys",
                blocks=20, pinned=True),
            rec(1, "evict_prefix", tenant="b", prefix_id="sys"),
        ]}
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False) as handle:
            json.dump(trace, handle)
            path = handle.name
        try:
            code = cli_main([
                "prefix-cache", path, "--capacity-blocks", "100",
                "--tenant-quota-blocks", "60",
                "--guaranteed-blocks", "20", "--json"])
            self.assertEqual(code, 1)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
