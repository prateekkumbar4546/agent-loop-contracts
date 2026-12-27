import json
import tempfile
import unittest
from pathlib import Path

from agent_loop_contracts import (
    LeaseGrant,
    LeaseLedger,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    check_leases,
    evaluate_leases,
    issue_lease,
    lease_contract,
    seeded_lease_cases,
)
from agent_loop_contracts.cli import main as cli_main


def acquire(index, holder, token, ttl=None, resource="record-1"):
    args = {"resource": resource, "holder": holder,
            "fencing_token": token,
            "lease_id": "lease-%s-%d" % (resource, token)}
    if ttl is not None:
        args["ttl_steps"] = ttl
    return {"index": index, "tool": "acquire_lease", "args": args,
            "status": "accepted"}


def write(index, holder, token, resource="record-1"):
    return {"index": index, "tool": "write_record",
            "args": {"resource": resource, "holder": holder,
                     "fencing_token": token,
                     "lease_id": "lease-%s-%d" % (resource, token)},
            "status": "accepted"}


class TestIssueLease(unittest.TestCase):
    def test_grant_round_trips(self):
        grant = issue_lease("record-1", "worker-a", 3, issued_step=2,
                            ttl_steps=5)
        self.assertEqual(grant.expires_step, 7)
        self.assertTrue(grant.is_live(6))
        self.assertFalse(grant.is_live(7))
        self.assertFalse(grant.is_live(1))
        clone = LeaseGrant.from_dict(grant.to_dict())
        self.assertEqual(clone, grant)

    def test_identical_issue_derives_same_id(self):
        one = issue_lease("record-1", "worker-a", 1)
        two = issue_lease("record-1", "worker-a", 1)
        self.assertEqual(one.lease_id, two.lease_id)

    def test_tampered_grant_rejected(self):
        data = issue_lease("record-1", "worker-a", 1).to_dict()
        data["holder"] = "worker-b"
        with self.assertRaises(ValueError):
            LeaseGrant.from_dict(data)

    def test_unknown_field_rejected(self):
        data = issue_lease("record-1", "worker-a", 1).to_dict()
        data["surprise"] = True
        with self.assertRaises(ValueError):
            LeaseGrant.from_dict(data)

    def test_invalid_grant_fields_rejected(self):
        for kwargs in ({"fencing_token": 0},
                       {"fencing_token": True},
                       {"ttl_steps": 0},
                       {"issued_step": -1}):
            merged = {"resource": "record-1", "holder": "worker-a",
                      "fencing_token": 1}
            merged.update(kwargs)
            with self.assertRaises(ValueError):
                issue_lease(**merged)


class TestLeaseLedger(unittest.TestCase):
    def test_acquire_mints_increasing_tokens(self):
        ledger = LeaseLedger()
        first = ledger.acquire("record-1", "worker-a", 0)
        self.assertTrue(first.allowed)
        self.assertEqual(first.grant.fencing_token, 1)
        ledger.release("record-1", "worker-a", 1, 1)
        second = ledger.acquire("record-1", "worker-b", 2)
        self.assertEqual(second.grant.fencing_token, 2)
        self.assertEqual(ledger.highest_token("record-1"), 2)

    def test_second_holder_refused_while_live(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0, ttl_steps=10)
        refused = ledger.acquire("record-1", "worker-b", 1)
        self.assertFalse(refused.allowed)
        self.assertEqual(refused.kind, "lease_held")
        self.assertEqual(ledger.highest_token("record-1"), 1)

    def test_same_holder_reacquire_renews_not_refences(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0, ttl_steps=2)
        again = ledger.acquire("record-1", "worker-a", 1, ttl_steps=5)
        self.assertTrue(again.allowed)
        self.assertEqual(again.kind, "lease_renewed")
        self.assertEqual(again.grant.fencing_token, 1)
        self.assertEqual(again.grant.expires_step, 6)

    def test_takeover_after_expiry_fences_stale_holder(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0, ttl_steps=2)
        takeover = ledger.acquire("record-1", "worker-b", 2,
                                  ttl_steps=5)
        self.assertEqual(takeover.grant.fencing_token, 2)
        stale = ledger.authorize_write("record-1", "worker-a", 1, 3)
        self.assertFalse(stale.allowed)
        self.assertEqual(stale.kind, "stale_write")
        fresh = ledger.authorize_write("record-1", "worker-b", 2, 3)
        self.assertTrue(fresh.allowed)

    def test_expired_write_refused_before_apply(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0, ttl_steps=2)
        ran = []
        decision = ledger.authorize_write(
            "record-1", "worker-a", 1, 2,
            apply=lambda: ran.append(True))
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "expired_write")
        self.assertEqual(ran, [])

    def test_authorized_write_runs_apply(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0, ttl_steps=5)
        ran = []
        decision = ledger.authorize_write(
            "record-1", "worker-a", 1, 1,
            apply=lambda: ran.append(True))
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kind, "write_authorized")
        self.assertEqual(ran, [True])

    def test_apply_failure_reported_not_swallowed(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0)

        def boom():
            raise RuntimeError("store down")

        decision = ledger.authorize_write(
            "record-1", "worker-a", 1, 1, apply=boom)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "write_failed")

    def test_unknown_and_wrong_holder_tokens_refused(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0)
        unknown = ledger.authorize_write("record-1", "worker-a", 9, 1)
        self.assertEqual(unknown.kind, "unknown_token_write")
        wrong = ledger.authorize_write("record-1", "worker-b", 1, 1)
        self.assertEqual(wrong.kind, "wrong_holder_write")
        none = ledger.authorize_write("record-2", "worker-a", 1, 1)
        self.assertEqual(none.kind, "write_without_lease")

    def test_write_after_release_refused(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0)
        ledger.release("record-1", "worker-a", 1, 1)
        decision = ledger.authorize_write("record-1", "worker-a", 1, 2)
        self.assertEqual(decision.kind, "write_after_release")

    def test_renew_extends_and_keeps_token(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0, ttl_steps=2)
        renewed = ledger.renew("record-1", "worker-a", 1, 1,
                               ttl_steps=5)
        self.assertTrue(renewed.allowed)
        self.assertEqual(renewed.grant.fencing_token, 1)
        self.assertEqual(renewed.grant.expires_step, 6)
        self.assertTrue(
            ledger.authorize_write("record-1", "worker-a", 1, 5).allowed)

    def test_renew_after_expiry_refused(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0, ttl_steps=2)
        refused = ledger.renew("record-1", "worker-a", 1, 2,
                               ttl_steps=5)
        self.assertFalse(refused.allowed)
        self.assertEqual(refused.kind, "renew_after_expiry")
        reacquired = ledger.acquire("record-1", "worker-a", 2,
                                    ttl_steps=5)
        self.assertEqual(reacquired.grant.fencing_token, 2)

    def test_release_by_non_holder_refused(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0)
        refused = ledger.release("record-1", "worker-b", 1, 1)
        self.assertFalse(refused.allowed)
        self.assertEqual(refused.kind, "release_by_non_holder")
        self.assertTrue(
            ledger.authorize_write("record-1", "worker-a", 1, 2).allowed)

    def test_duplicate_release_is_idempotent(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 0)
        self.assertTrue(ledger.release("record-1", "worker-a", 1, 1).allowed)
        again = ledger.release("record-1", "worker-a", 1, 2)
        self.assertTrue(again.allowed)
        self.assertEqual(again.kind, "already_released")

    def test_step_clock_never_runs_backwards(self):
        ledger = LeaseLedger()
        ledger.acquire("record-1", "worker-a", 5, ttl_steps=2)
        refused = ledger.authorize_write("record-1", "worker-a", 1, 3)
        self.assertFalse(refused.allowed)
        self.assertEqual(refused.kind, "step_regression")

    def test_invalid_requests_refused_not_raised(self):
        ledger = LeaseLedger()
        self.assertEqual(
            ledger.acquire("", "worker-a", 0).kind, "invalid_request")
        self.assertEqual(
            ledger.authorize_write("record-1", "worker-a", 0, 0).kind,
            "invalid_request")


class TestCheckLeases(unittest.TestCase):
    def test_stale_write_named(self):
        report = check_leases(
            [acquire(0, "worker-a", 1, ttl=2),
             acquire(2, "worker-b", 2, ttl=5),
             write(3, "worker-a", 1)],
            write_tools=["write_record"])
        self.assertFalse(report.ok)
        self.assertEqual(report.kinds(), ["stale_write"])
        self.assertEqual(report.writes_checked, 1)
        self.assertEqual(report.authorized_writes, 0)
        self.assertEqual(report.highest_tokens, {"record-1": 2})

    def test_write_tool_without_token_named(self):
        report = check_leases(
            [{"index": 0, "tool": "write_record",
              "args": {"value": 1}, "status": "accepted"}],
            write_tools=["write_record"])
        self.assertEqual(report.kinds(), ["write_without_token"])

    def test_denied_acquire_never_stood(self):
        denied = acquire(1, "worker-b", 2, ttl=10)
        denied["status"] = "violated"
        report = check_leases(
            [acquire(0, "worker-a", 1, ttl=10), denied,
             write(2, "worker-a", 1)],
            write_tools=["write_record"])
        self.assertTrue(report.ok, report.summary())
        self.assertEqual(report.authorized_writes, 1)

    def test_actor_field_names_the_holder(self):
        record = write(1, "worker-a", 1)
        record["args"]["actor"] = record["args"].pop("holder")
        report = check_leases(
            [acquire(0, "worker-a", 1, ttl=10), record],
            write_tools=["write_record"])
        self.assertTrue(report.ok, report.summary())

    def test_renew_after_expiry_named(self):
        renew = {"index": 2, "tool": "renew_lease",
                 "args": {"resource": "record-1", "holder": "worker-a",
                          "fencing_token": 1, "ttl_steps": 5},
                 "status": "accepted"}
        report = check_leases([acquire(0, "worker-a", 1, ttl=2), renew])
        self.assertEqual(report.kinds(), ["renew_after_expiry"])

    def test_report_serialises(self):
        report = check_leases([write(0, "worker-a", 1)],
                              write_tools=["write_record"])
        data = report.to_dict()
        self.assertEqual(data["verdict"], "violated")
        self.assertEqual(data["findings"][0]["kind"],
                         "write_without_lease")
        self.assertIn("verdict: violated", report.summary())

    def test_seeded_cases(self):
        result = evaluate_leases()
        self.assertEqual(result["caught"], 9)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 9)
        self.assertEqual(len(seeded_lease_cases()), 18)


class TestLeaseContractAndCli(unittest.TestCase):
    def test_trajectory_contract_catches_stale_write(self):
        def stale_writer(state, i):
            if i == 0:
                return StepOutcome(
                    state, tool="acquire_lease",
                    args={"resource": "record-1", "holder": "worker-a",
                          "fencing_token": 1, "ttl_steps": 1},
                    tokens=10)
            if i == 1:
                return StepOutcome(
                    state, tool="acquire_lease",
                    args={"resource": "record-1", "holder": "worker-b",
                          "fencing_token": 2, "ttl_steps": 5},
                    tokens=10)
            state["written_by"] = "worker-a"
            return StepOutcome(
                state, tool="write_record",
                args={"resource": "record-1", "holder": "worker-a",
                      "fencing_token": 1},
                tokens=10, done=True)

        config = LoopConfig(trajectory_contracts=[
            lease_contract(write_tools=["write_record"])])
        result = LoopRunner(config).run(
            stale_writer, {"written_by": None})
        self.assertEqual(result.status, "violation")
        self.assertIsNone(result.final_state["written_by"])

    def test_cli_leases_exit_codes(self):
        stale = {"records": [acquire(0, "worker-a", 1, ttl=2),
                             acquire(2, "worker-b", 2, ttl=5),
                             write(3, "worker-a", 1)]}
        clean = {"records": [acquire(0, "worker-a", 1, ttl=5),
                             write(1, "worker-a", 1)]}
        with tempfile.TemporaryDirectory() as tmp:
            stale_path = str(Path(tmp) / "stale.json")
            clean_path = str(Path(tmp) / "clean.json")
            Path(stale_path).write_text(json.dumps(stale))
            Path(clean_path).write_text(json.dumps(clean))
            self.assertEqual(cli_main(
                ["leases", stale_path, "--write-tools", "write_record"]),
                1)
            self.assertEqual(cli_main(
                ["leases", clean_path, "--write-tools", "write_record",
                 "--json"]), 0)


if __name__ == "__main__":
    unittest.main()
