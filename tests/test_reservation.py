import json
import os
import tempfile
import unittest

from agent_loop_contracts import (
    LoopConfig,
    LoopRunner,
    Reservation,
    ReservationLedger,
    StepOutcome,
    check_reservations,
    evaluate_reservations,
    reservation_contract,
    seeded_reservation_cases,
)
from agent_loop_contracts.cli import main as cli_main


def rec(index, tool, **args):
    return {"index": index, "tool": tool, "args": args,
            "status": "accepted"}


class LedgerTest(unittest.TestCase):
    def test_reserve_and_partial_spend_arithmetic(self):
        ledger = ReservationLedger(1000)
        decision = ledger.reserve("researcher", 700, 0, ttl_steps=5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kind, "reservation_granted")
        self.assertEqual(decision.expires_step, 5)
        self.assertEqual(
            (decision.available, decision.reserved,
             decision.committed), (300, 700, 0))
        rid = decision.reservation_id
        decision = ledger.spend(rid, 250, 1, holder="researcher")
        self.assertTrue(decision.allowed)
        self.assertEqual(
            (decision.available, decision.reserved,
             decision.committed), (300, 450, 250))
        entry = ledger.get(rid)
        self.assertEqual(entry.remaining, 450)
        self.assertEqual(entry.status, "live")

    def test_pool_invariant_holds_across_actions(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 400, 0, ttl_steps=2, reservation_id="r1")
        ledger.reserve("b", 400, 0, ttl_steps=9, reservation_id="r2")
        ledger.spend("r1", 100, 1)
        ledger.release("r2", 1)
        ledger.reclaim(2)
        snap = ledger.snapshot()
        self.assertEqual(
            snap["available"] + snap["reserved"]
            + snap["committed"], 1000)
        self.assertEqual(snap["committed"], 100)
        self.assertEqual(snap["reclaimed_total"], 300)
        self.assertEqual(snap["released_total"], 400)

    def test_over_reservation_refused_with_numbers(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 700, 0, ttl_steps=5)
        decision = ledger.reserve("b", 700, 1, ttl_steps=5)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "insufficient_capacity")
        self.assertIn("300 available", decision.message)
        self.assertEqual(ledger.available, 300)

    def test_expiry_reclaims_and_sibling_can_reserve(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 700, 0, ttl_steps=2, reservation_id="r1")
        refused = ledger.reserve("b", 700, 1, ttl_steps=5,
                                 reservation_id="r2")
        self.assertFalse(refused.allowed)
        granted = ledger.reserve("b", 700, 2, ttl_steps=5,
                                 reservation_id="r2")
        self.assertTrue(granted.allowed)
        self.assertEqual(granted.reclaimed, 700)
        self.assertEqual(ledger.get("r1").status, "expired")
        self.assertEqual(ledger.reclaimed_total, 700)

    def test_spend_on_last_valid_step_and_at_expiry(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 500, 0, ttl_steps=2, reservation_id="r1")
        self.assertTrue(ledger.spend("r1", 200, 1).allowed)
        decision = ledger.spend("r1", 100, 2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "spend_after_expiry")
        self.assertEqual(ledger.committed, 200)
        self.assertEqual(ledger.available, 800)

    def test_spent_units_are_never_reclaimed(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 500, 0, ttl_steps=1, reservation_id="r1")
        ledger.spend("r1", 500, 0)
        decision = ledger.reclaim(5)
        self.assertEqual(decision.kind, "nothing_to_reclaim")
        self.assertEqual(ledger.available, 500)
        self.assertEqual(ledger.get("r1").status, "spent")

    def test_overspend_refused_whole(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 600, 0, ttl_steps=5, reservation_id="r1")
        ledger.spend("r1", 400, 1)
        decision = ledger.spend("r1", 201, 2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "spend_exceeds_reservation")
        self.assertEqual(ledger.committed, 400)
        self.assertTrue(ledger.spend("r1", 200, 2).allowed)

    def test_release_returns_remainder_and_is_idempotent(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 700, 0, ttl_steps=5, reservation_id="r1")
        ledger.spend("r1", 200, 1)
        decision = ledger.release("r1", 2, holder="a")
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.amount, 500)
        self.assertEqual(ledger.available, 800)
        again = ledger.release("r1", 3)
        self.assertTrue(again.allowed)
        self.assertEqual(again.kind, "already_released")
        spend = ledger.spend("r1", 1, 3)
        self.assertEqual(spend.kind, "spend_after_release")

    def test_renew_extends_live_reservation(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 500, 0, ttl_steps=2, reservation_id="r1")
        decision = ledger.renew("r1", 1, ttl_steps=5, holder="a")
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.expires_step, 6)
        self.assertTrue(ledger.spend("r1", 500, 5).allowed)

    def test_renew_after_expiry_refused(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 500, 0, ttl_steps=2, reservation_id="r1")
        decision = ledger.renew("r1", 2, ttl_steps=5)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "renew_after_expiry")
        self.assertEqual(ledger.available, 1000)

    def test_renewal_that_extends_nothing_refused(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 500, 0, ttl_steps=5, reservation_id="r1")
        decision = ledger.renew("r1", 1, ttl_steps=2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "renewal_not_extension")
        self.assertEqual(ledger.get("r1").expires_step, 5)

    def test_ttl_and_lifetime_caps(self):
        ledger = ReservationLedger(1000, max_ttl_steps=3,
                                   max_lifetime_steps=5)
        decision = ledger.reserve("a", 100, 0, ttl_steps=4)
        self.assertEqual(decision.kind, "ttl_exceeds_policy")
        ledger.reserve("a", 100, 0, ttl_steps=3, reservation_id="r1")
        decision = ledger.renew("r1", 3 - 1, ttl_steps=3)
        # Expiry would move to step 5, lifetime 5, allowed.
        self.assertTrue(decision.allowed)
        decision = ledger.renew("r1", 4, ttl_steps=2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "ttl_exceeds_policy")

    def test_holder_share_cap(self):
        ledger = ReservationLedger(1000, max_holder_share=0.6)
        decision = ledger.reserve("a", 700, 0, ttl_steps=5)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "holder_share_exceeded")
        self.assertTrue(
            ledger.reserve("a", 600, 0, ttl_steps=5).allowed)
        # A second reservation for the same holder also counts.
        decision = ledger.reserve("a", 1, 0, ttl_steps=5)
        self.assertEqual(decision.kind, "holder_share_exceeded")
        self.assertTrue(
            ledger.reserve("b", 400, 0, ttl_steps=5).allowed)

    def test_share_cap_counts_remaining_not_spent(self):
        ledger = ReservationLedger(1000, max_holder_share=0.6)
        ledger.reserve("a", 600, 0, ttl_steps=5, reservation_id="r1")
        ledger.spend("r1", 600, 1)
        self.assertTrue(
            ledger.reserve("a", 400, 1, ttl_steps=5).allowed)

    def test_id_retry_conflict_and_reuse(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 700, 0, ttl_steps=5, reservation_id="r1")
        retry = ledger.reserve("a", 700, 0, ttl_steps=5,
                               reservation_id="r1")
        self.assertTrue(retry.allowed)
        self.assertEqual(retry.kind, "reservation_retry")
        self.assertEqual(ledger.reserved, 700)
        conflict = ledger.reserve("a", 600, 0, ttl_steps=5,
                                  reservation_id="r1")
        self.assertEqual(conflict.kind, "reservation_id_conflict")
        ledger.release("r1", 1)
        reuse = ledger.reserve("b", 100, 1, ttl_steps=5,
                               reservation_id="r1")
        self.assertFalse(reuse.allowed)
        self.assertEqual(reuse.kind, "reservation_id_reuse")

    def test_wrong_holder_and_unknown(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 500, 0, ttl_steps=5, reservation_id="r1")
        self.assertEqual(
            ledger.spend("r1", 1, 1, holder="b").kind,
            "wrong_holder")
        self.assertEqual(
            ledger.release("r1", 1, holder="b").kind,
            "wrong_holder")
        self.assertEqual(
            ledger.renew("r1", 1, ttl_steps=9, holder="b").kind,
            "wrong_holder")
        self.assertEqual(
            ledger.spend("ghost", 1, 1).kind, "unknown_reservation")
        self.assertEqual(ledger.committed, 0)
        self.assertEqual(ledger.get("r1").status, "live")

    def test_step_regression_refused(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 500, 5, ttl_steps=2, reservation_id="r1")
        decision = ledger.spend("r1", 100, 3)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "step_regression")
        self.assertEqual(ledger.committed, 0)

    def test_invalid_inputs_fail_closed(self):
        ledger = ReservationLedger(1000)
        for decision in (
                ledger.reserve("", 100, 0, ttl_steps=5),
                ledger.reserve("a", 0, 0, ttl_steps=5),
                ledger.reserve("a", True, 0, ttl_steps=5),
                ledger.reserve("a", 100, 0, ttl_steps=0),
                ledger.spend("r1", -1, 0),
                ledger.reserve("a", 100, -1, ttl_steps=5)):
            self.assertFalse(decision.allowed)
        self.assertEqual(ledger.available, 1000)
        with self.assertRaises(ValueError):
            ReservationLedger(0)
        with self.assertRaises(ValueError):
            ReservationLedger(1000, max_holder_share=1.5)
        with self.assertRaises(ValueError):
            ReservationLedger(1000, max_ttl_steps=0)

    def test_auto_ids_are_unique(self):
        ledger = ReservationLedger(1000)
        first = ledger.reserve("a", 100, 0, ttl_steps=5)
        second = ledger.reserve("b", 100, 0, ttl_steps=5)
        self.assertNotEqual(first.reservation_id,
                            second.reservation_id)

    def test_reservation_serialisation_round_trip(self):
        ledger = ReservationLedger(1000)
        ledger.reserve("a", 500, 0, ttl_steps=5, reservation_id="r1")
        ledger.spend("r1", 125, 1)
        data = ledger.get("r1").to_dict()
        restored = Reservation.from_dict(data)
        self.assertEqual(restored, ledger.get("r1"))
        self.assertEqual(restored.remaining, 375)
        tampered = dict(data, spent=0)
        with self.assertRaises(ValueError):
            Reservation.from_dict(tampered)
        unknown = dict(data, surprise=1)
        with self.assertRaises(ValueError):
            Reservation.from_dict(unknown)


class CheckReservationsTest(unittest.TestCase):
    def test_seeded_cases(self):
        result = evaluate_reservations()
        self.assertEqual(result["caught"], 10)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 10)
        self.assertEqual(len(seeded_reservation_cases()), 20)

    def test_report_counts_and_summary(self):
        records = [
            rec(0, "reserve_budget", holder="a", amount=700,
                ttl_steps=2, reservation_id="r1"),
            rec(2, "reserve_budget", holder="b", amount=700,
                ttl_steps=5, reservation_id="r2"),
            rec(3, "spend_reservation", reservation_id="r2",
                amount=700, holder="b"),
        ]
        report = check_reservations(records, 1000)
        self.assertTrue(report.ok)
        self.assertEqual(report.granted, 2)
        self.assertEqual(report.reclaimed_total, 700)
        self.assertEqual(report.expired, 1)
        self.assertEqual(report.final_committed, 700)
        self.assertEqual(report.final_available, 300)
        self.assertIn("verdict: ok", report.summary())
        json.dumps(report.to_dict())

    def test_invalid_record_is_a_finding(self):
        records = [rec(0, "reserve_budget", holder="a",
                       amount="lots", ttl_steps=5,
                       reservation_id="r1")]
        report = check_reservations(records, 1000)
        self.assertFalse(report.ok)
        self.assertEqual(report.kinds(),
                         ["invalid_reservation_record"])

    def test_action_argument_form_and_status_filter(self):
        records = [
            rec(0, "budget", action="reserve", holder="a",
                amount=500, ttl_steps=5, reservation_id="r1"),
            {"index": 1, "tool": "budget", "status": "violated",
             "args": {"action": "spend", "reservation_id": "r1",
                      "amount": 900}},
            rec(2, "budget", action="spend", reservation_id="r1",
                amount=500),
        ]
        report = check_reservations(records, 1000)
        self.assertTrue(report.ok)
        self.assertEqual(report.actions_checked, 2)

    def test_refused_reserve_then_spend_reports_both(self):
        records = [
            rec(0, "reserve_budget", holder="a", amount=700,
                ttl_steps=5, reservation_id="r1"),
            rec(1, "reserve_budget", holder="b", amount=700,
                ttl_steps=5, reservation_id="r2"),
            rec(2, "spend_reservation", reservation_id="r2",
                amount=100),
        ]
        report = check_reservations(records, 1000)
        self.assertEqual(
            report.kinds(),
            ["over_reservation", "spend_unknown_reservation"])


class RunnerAndCliTest(unittest.TestCase):
    def test_trajectory_contract_rolls_back_expired_spend(self):
        def agent(state, i):
            if i == 0:
                return StepOutcome(
                    state, tool="reserve_budget",
                    args={"holder": "researcher", "amount": 700,
                          "ttl_steps": 2, "reservation_id": "r1"},
                    tokens=10)
            if i == 1:
                return StepOutcome(state, tool="search", tokens=10)
            state["spent_after_expiry"] = True
            return StepOutcome(
                state, tool="spend_reservation",
                args={"reservation_id": "r1", "amount": 700,
                      "holder": "researcher"},
                tokens=10, done=True)

        config = LoopConfig(
            trajectory_contracts=[reservation_contract(1000)])
        result = LoopRunner(config).run(
            agent, {"spent_after_expiry": False})
        self.assertEqual(result.status, "violation")
        self.assertFalse(result.final_state["spent_after_expiry"])

    def test_cli_reservations_exit_codes(self):
        records = [
            rec(0, "reserve_budget", holder="a", amount=700,
                ttl_steps=2, reservation_id="r1"),
            rec(2, "spend_reservation", reservation_id="r1",
                amount=100, holder="a"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trace.json")
            with open(path, "w") as handle:
                json.dump({"records": records}, handle)
            self.assertEqual(
                cli_main(["reservations", path,
                          "--capacity", "1000"]), 1)
            self.assertEqual(
                cli_main(["reservations", path, "--capacity",
                          "1000", "--json"]), 1)
            clean = [records[0],
                     rec(1, "spend_reservation",
                         reservation_id="r1", amount=100,
                         holder="a")]
            with open(path, "w") as handle:
                json.dump({"records": clean}, handle)
            self.assertEqual(
                cli_main(["reservations", path,
                          "--capacity", "1000"]), 0)


if __name__ == "__main__":
    unittest.main()
