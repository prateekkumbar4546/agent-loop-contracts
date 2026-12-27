import json
import os
import tempfile
import unittest

from agent_loop_contracts import (
    BreakerLedger,
    BreakerPolicy,
    CircuitBreaker,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    breaker_contract,
    check_breakers,
    evaluate_breakers,
    seeded_breaker_cases,
)
from agent_loop_contracts.cli import main as cli_main


def call_record(index, outcome, dependency="payments"):
    return {"index": index, "tool": "call_dependency",
            "args": {"dependency": dependency, "outcome": outcome},
            "status": "accepted"}


class TestPolicy(unittest.TestCase):
    def test_defaults(self):
        policy = BreakerPolicy()
        self.assertEqual(policy.failure_threshold, 3)
        self.assertEqual(policy.cooldown_steps, 5)

    def test_invalid_values_refused(self):
        for kwargs in ({"failure_threshold": 0},
                       {"cooldown_steps": 0},
                       {"half_open_probes": 0},
                       {"success_threshold": 0},
                       {"failure_threshold": True},
                       {"backoff_factor": 0.5},
                       {"backoff_factor": float("inf")},
                       {"cooldown_steps": 5, "max_cooldown_steps": 4}):
            with self.assertRaises(ValueError):
                BreakerPolicy(**kwargs)

    def test_success_threshold_must_be_reachable(self):
        with self.assertRaises(ValueError):
            BreakerPolicy(half_open_probes=1, success_threshold=2)

    def test_grown_cooldown_caps(self):
        policy = BreakerPolicy(cooldown_steps=5, backoff_factor=2.0,
                               max_cooldown_steps=12)
        self.assertEqual(policy.grown_cooldown(5), 10)
        self.assertEqual(policy.grown_cooldown(10), 12)
        self.assertEqual(policy.grown_cooldown(12), 12)

    def test_round_trip_and_fingerprint(self):
        policy = BreakerPolicy(failure_threshold=2, cooldown_steps=4,
                               half_open_probes=2, success_threshold=2,
                               backoff_factor=1.5,
                               max_cooldown_steps=20)
        self.assertEqual(BreakerPolicy.from_dict(policy.to_dict()),
                         policy)
        tampered = policy.to_dict()
        tampered["failure_threshold"] = 9
        with self.assertRaises(ValueError):
            BreakerPolicy.from_dict(tampered)
        unknown = policy.to_dict()
        unknown["surprise"] = 1
        with self.assertRaises(ValueError):
            BreakerPolicy.from_dict(unknown)


class TestLiveGate(unittest.TestCase):
    def breaker(self, **kwargs):
        return CircuitBreaker("payments", BreakerPolicy(**kwargs))

    def trip(self, breaker, start=0):
        decision = None
        for step in range(start, start + 3):
            decision = breaker.call(
                step, apply=lambda: (_ for _ in ()).throw(
                    RuntimeError("down")))
        return decision

    def test_success_resets_consecutive_failures(self):
        breaker = self.breaker()
        breaker.admit(0)
        breaker.record_failure(0)
        breaker.admit(1)
        breaker.record_failure(1)
        breaker.admit(2)
        decision = breaker.record_success(2)
        self.assertEqual(decision.kind, "call_succeeded")
        self.assertEqual(breaker.consecutive_failures, 0)
        breaker.admit(3)
        breaker.record_failure(3)
        breaker.admit(4)
        decision = breaker.record_failure(4)
        self.assertEqual(decision.kind, "call_failed")
        self.assertEqual(breaker.state, "closed")

    def test_trips_at_threshold_and_refuses_without_running(self):
        breaker = self.breaker()
        decision = self.trip(breaker)
        self.assertEqual(decision.kind, "breaker_tripped")
        self.assertEqual(breaker.state, "open")
        self.assertEqual(decision.retry_step, 7)
        ran = []
        refused = breaker.call(3, apply=lambda: ran.append(1))
        self.assertFalse(refused.allowed)
        self.assertEqual(refused.kind, "circuit_open")
        self.assertEqual(refused.retry_step, 7)
        self.assertEqual(ran, [])
        self.assertEqual(breaker.state_at(6), "open")
        self.assertEqual(breaker.state_at(7), "half_open")

    def test_probe_at_retry_step_closes_on_success(self):
        breaker = self.breaker()
        self.trip(breaker)
        decision = breaker.call(7, apply=lambda: "receipt")
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kind, "breaker_closed")
        self.assertEqual(decision.result, "receipt")
        self.assertEqual(breaker.state, "closed")
        self.assertEqual(breaker.consecutive_failures, 0)

    def test_probe_failure_reopens_with_grown_cooldown(self):
        breaker = self.breaker()
        self.trip(breaker)
        decision = breaker.call(
            7, apply=lambda: (_ for _ in ()).throw(RuntimeError()))
        self.assertEqual(decision.kind, "breaker_reopened")
        self.assertEqual(decision.retry_step, 17)
        self.assertFalse(breaker.admit(16).allowed)
        self.assertTrue(breaker.admit(17).allowed)

    def test_reopen_cooldown_caps(self):
        breaker = self.breaker(max_cooldown_steps=8)
        self.trip(breaker)
        breaker.admit(7)
        decision = breaker.record_failure(7)
        self.assertEqual(decision.retry_step, 15)

    def test_fixed_cooldown_when_backoff_is_one(self):
        breaker = self.breaker(backoff_factor=1.0)
        self.trip(breaker)
        breaker.admit(7)
        decision = breaker.record_failure(7)
        self.assertEqual(decision.retry_step, 12)

    def test_outcome_without_admission_refused(self):
        breaker = self.breaker()
        self.assertEqual(breaker.record_success(0).kind,
                         "no_pending_call")
        self.assertEqual(breaker.record_failure(0).kind,
                         "no_pending_call")
        self.assertEqual(breaker.state, "closed")
        self.assertEqual(breaker.consecutive_failures, 0)

    def test_late_outcome_neither_closes_nor_extends(self):
        breaker = self.breaker()
        for _ in range(5):
            breaker.admit(0)
        for _ in range(3):
            breaker.record_failure(0)
        self.assertEqual(breaker.state, "open")
        self.assertEqual(breaker.retry_step, 5)
        late_success = breaker.record_success(1)
        self.assertEqual(late_success.kind, "late_outcome_ignored")
        self.assertEqual(breaker.state, "open")
        late_failure = breaker.record_failure(2)
        self.assertEqual(late_failure.kind, "late_outcome_ignored")
        self.assertEqual(breaker.retry_step, 5)

    def test_probe_limit_with_concurrent_probes(self):
        breaker = self.breaker(half_open_probes=2,
                               success_threshold=2)
        self.trip(breaker)
        self.assertEqual(breaker.admit(7).kind, "probe_allowed")
        self.assertEqual(breaker.admit(7).kind, "probe_allowed")
        refused = breaker.admit(7)
        self.assertFalse(refused.allowed)
        self.assertEqual(refused.kind, "probe_limit_reached")
        first = breaker.record_success(8)
        self.assertEqual(first.kind, "probe_succeeded")
        self.assertEqual(breaker.state, "half_open")
        second = breaker.record_success(8)
        self.assertEqual(second.kind, "breaker_closed")

    def test_step_regression_refused(self):
        breaker = self.breaker()
        breaker.admit(5)
        decision = breaker.record_success(4)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "step_regression")
        self.assertEqual(breaker.snapshot()["pending_calls"], 1)

    def test_invalid_step_and_dependency(self):
        breaker = self.breaker()
        self.assertEqual(breaker.admit(-1).kind, "invalid_request")
        self.assertEqual(breaker.admit(True).kind, "invalid_request")
        with self.assertRaises(ValueError):
            CircuitBreaker("")
        with self.assertRaises(ValueError):
            CircuitBreaker("payments", policy="strict")

    def test_call_without_apply_only_admits(self):
        breaker = self.breaker()
        decision = breaker.call(0)
        self.assertTrue(decision.allowed)
        self.assertEqual(breaker.snapshot()["pending_calls"], 1)
        breaker.record_success(0)
        self.assertEqual(breaker.snapshot()["pending_calls"], 0)

    def test_reset_clears_history(self):
        breaker = self.breaker()
        self.trip(breaker)
        decision = breaker.reset(3)
        self.assertEqual(decision.kind, "breaker_reset")
        self.assertEqual(breaker.state, "closed")
        self.assertTrue(breaker.admit(3).allowed)


class TestLedger(unittest.TestCase):
    def test_unknown_dependency_fails_closed(self):
        ledger = BreakerLedger()
        ran = []
        decision = ledger.call("payments", 0,
                               apply=lambda: ran.append(1))
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "unknown_dependency")
        self.assertEqual(ran, [])

    def test_register_and_independence(self):
        ledger = BreakerLedger()
        ledger.register("payments")
        ledger.register("shipping")
        for step in range(3):
            ledger.admit("payments", step)
            ledger.record_failure("payments", step)
        self.assertFalse(ledger.admit("payments", 3).allowed)
        self.assertTrue(ledger.admit("shipping", 3).allowed)
        self.assertEqual(ledger.dependencies(),
                         ("payments", "shipping"))
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot["payments"]["state"], "open")
        self.assertEqual(snapshot["shipping"]["state"], "closed")

    def test_duplicate_registration_refused(self):
        ledger = BreakerLedger()
        ledger.register("payments")
        with self.assertRaises(ValueError):
            ledger.register("payments", BreakerPolicy(
                failure_threshold=1))

    def test_default_policy_admits_new_dependencies(self):
        ledger = BreakerLedger(
            default_policy=BreakerPolicy(failure_threshold=1))
        ledger.admit("payments", 0)
        decision = ledger.record_failure("payments", 0)
        self.assertEqual(decision.kind, "breaker_tripped")
        self.assertEqual(ledger.dependencies(), ("payments",))


class TestCheckBreakers(unittest.TestCase):
    def test_clean_trace_counts(self):
        records = [call_record(0, "failure"),
                   call_record(1, "failure"),
                   call_record(2, "failure"),
                   call_record(7, "success"),
                   call_record(8, "success")]
        report = check_breakers(records)
        self.assertTrue(report.ok)
        self.assertEqual(report.calls_checked, 5)
        self.assertEqual(report.admitted_calls, 5)
        self.assertEqual(report.trips, 1)
        self.assertEqual(report.closes, 1)
        self.assertEqual(report.final_states, {"payments": "closed"})
        self.assertEqual(report.to_dict()["verdict"], "ok")
        self.assertIn("verdict: ok", report.summary())

    def test_call_while_open_named(self):
        records = [call_record(0, "failure"),
                   call_record(1, "failure"),
                   call_record(2, "failure"),
                   call_record(3, "success")]
        report = check_breakers(records)
        self.assertFalse(report.ok)
        self.assertEqual(report.kinds(), ["call_while_open"])
        self.assertEqual(report.refused_calls, 1)
        self.assertEqual(report.final_states, {"payments": "open"})

    def test_tools_name_the_dependency(self):
        records = [
            {"index": i, "tool": "payments_api",
             "args": {"ok": False}, "status": "accepted"}
            for i in range(3)]
        records.append(
            {"index": 3, "tool": "payments_api",
             "args": {"ok": True}, "status": "accepted"})
        records.append(
            {"index": 4, "tool": "other_tool", "args": {},
             "status": "accepted"})
        report = check_breakers(records, tools=["payments_api"])
        self.assertEqual(report.kinds(), ["call_while_open"])
        self.assertEqual(report.calls_checked, 4)
        self.assertEqual(report.dependencies, ("payments_api",))

    def test_unknown_and_invalid_records(self):
        report = check_breakers(
            [call_record(0, "success", "shipping")],
            policies={"payments": BreakerPolicy()})
        self.assertEqual(report.kinds(), ["unknown_dependency"])
        report = check_breakers([call_record(0, "timeout")])
        self.assertEqual(report.kinds(), ["invalid_breaker_record"])

    def test_policy_dicts_accepted(self):
        records = [call_record(0, "failure"),
                   call_record(1, "success")]
        report = check_breakers(
            records,
            policies={"payments": {"failure_threshold": 1,
                                   "cooldown_steps": 5}})
        self.assertEqual(report.kinds(), ["call_while_open"])

    def test_ungraded_records_ignored(self):
        records = [{"index": 0, "tool": "think", "args": {},
                    "status": "accepted"},
                   call_record(1, "success")]
        report = check_breakers(records)
        self.assertTrue(report.ok)
        self.assertEqual(report.calls_checked, 1)

    def test_seeded_cases(self):
        result = evaluate_breakers()
        self.assertEqual(result["caught"], 9)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 9)
        self.assertEqual(len(seeded_breaker_cases()), 18)


class TestContractAndCli(unittest.TestCase):
    def test_trajectory_contract_rolls_back_call_while_open(self):
        def retry_storm(state, i):
            state["attempts"] += 1
            return StepOutcome(
                state, tool="call_dependency",
                args={"dependency": "payments",
                      "outcome": "failure"},
                tokens=10, done=(i == 3))

        config = LoopConfig(
            trajectory_contracts=[breaker_contract()])
        result = LoopRunner(config).run(retry_storm, {"attempts": 0})
        self.assertEqual(result.status, "violation")
        self.assertEqual(result.final_state["attempts"], 3)

    def test_cli_breakers_exit_codes(self):
        records = [call_record(0, "failure"),
                   call_record(1, "failure"),
                   call_record(2, "failure"),
                   call_record(3, "success")]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trace.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"records": records}, handle)
            self.assertEqual(cli_main(["breakers", path]), 1)
            self.assertEqual(
                cli_main(["breakers", path, "--json"]), 1)
            self.assertEqual(
                cli_main(["breakers", path,
                          "--failure-threshold", "5"]), 0)


if __name__ == "__main__":
    unittest.main()
