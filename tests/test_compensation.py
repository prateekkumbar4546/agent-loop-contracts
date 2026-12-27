import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_loop_contracts import (
    EffectPlan,
    LoopConfig,
    LoopRunner,
    SagaLedger,
    StepOutcome,
    check_compensations,
    compensation_contract,
    declare_effect,
    evaluate_compensations,
    seeded_compensation_cases,
)


def charge_plan(**kw):
    kw.setdefault("effect_id", "charge-1")
    return declare_effect(
        "charge", {"amount": 50, "account": "a1"},
        compensation_tool="refund",
        compensation_args={"amount": 50, "account": "a1",
                           "idempotency_key": "refund-1"},
        compensation_idempotent=True, **kw)


def reserve_plan(**kw):
    kw.setdefault("effect_id", "reserve-1")
    return declare_effect(
        "reserve_stock", {"sku": "s1", "qty": 2},
        compensation_tool="release_stock",
        compensation_args={"sku": "s1", "qty": 2,
                           "idempotency_key": "release-1"},
        compensation_idempotent=True, **kw)


def effect(plan, index, status="accepted"):
    return {"index": index, "tool": plan.tool,
            "args": dict(plan.args, effect_id=plan.effect_id),
            "status": status}


def undo(plan, index, status="accepted"):
    return {"index": index, "tool": plan.compensation_tool,
            "args": dict(plan.compensation_args,
                         compensates=plan.effect_id),
            "status": status}


class TestDeclareEffect(unittest.TestCase):
    def test_missing_compensation_refused_at_declaration(self):
        with self.assertRaises(ValueError):
            declare_effect("charge", {"amount": 50})

    def test_non_idempotent_compensation_refused(self):
        with self.assertRaises(ValueError):
            declare_effect("charge", {"amount": 50},
                           compensation_tool="refund")

    def test_reversible_effect_needs_no_compensation(self):
        plan = declare_effect("write_note", {"text": "x"},
                              irreversible=False, effect_id="note-1")
        self.assertFalse(plan.needs_compensation)

    def test_derived_id_is_deterministic(self):
        one = charge_plan(effect_id=None)
        two = charge_plan(effect_id=None)
        self.assertEqual(one.effect_id, two.effect_id)

    def test_serialisation_round_trip_and_tamper(self):
        original = charge_plan()
        restored = EffectPlan.from_dict(
            json.loads(json.dumps(original.to_dict())))
        self.assertEqual(restored.fingerprint, original.fingerprint)
        tampered = dict(original.to_dict(),
                        compensation_tool="void_charge")
        with self.assertRaises(ValueError):
            EffectPlan.from_dict(tampered)
        unknown = dict(original.to_dict(), note="extra")
        with self.assertRaises(ValueError):
            EffectPlan.from_dict(unknown)


class TestSagaLedger(unittest.TestCase):
    def test_missing_compensation_fails_closed_before_apply(self):
        applied = []
        ledger = SagaLedger()
        bare = EffectPlan(effect_id="bare-1", tool="charge",
                          args={"amount": 50})
        decision = ledger.commit(bare, apply=lambda: applied.append(1))
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "missing_compensation")
        self.assertEqual(applied, [])
        self.assertEqual(ledger.committed_ids, ())

    def test_non_idempotent_compensation_refused_before_apply(self):
        applied = []
        ledger = SagaLedger()
        shaky = EffectPlan(
            effect_id="shaky-1", tool="charge", args={"amount": 50},
            compensation_tool="refund",
            compensation_args={"amount": 50},
            compensation_idempotent=False)
        decision = ledger.commit(shaky, apply=lambda: applied.append(1))
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "compensation_not_idempotent")
        self.assertEqual(applied, [])

    def test_duplicate_effect_id_and_key_conflict_refused(self):
        ledger = SagaLedger()
        self.assertTrue(ledger.commit(charge_plan()).allowed)
        again = ledger.commit(charge_plan())
        self.assertEqual(again.kind, "duplicate_effect_id")
        clash = declare_effect(
            "charge", {"amount": 20, "account": "a1"},
            compensation_tool="refund",
            compensation_args={"amount": 20, "account": "a1",
                               "idempotency_key": "refund-1"},
            compensation_idempotent=True, effect_id="charge-2")
        decision = ledger.commit(clash)
        self.assertEqual(decision.kind, "compensation_key_conflict")

    def test_failed_apply_does_not_commit_or_owe_compensation(self):
        def boom():
            raise RuntimeError("gateway timeout")

        ledger = SagaLedger(handlers={"refund": lambda plan: None})
        decision = ledger.commit(charge_plan(), apply=boom)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "effect_failed")
        self.assertEqual(ledger.pending_ids, ())
        self.assertEqual(ledger.rollback().verdict,
                         "nothing_to_compensate")

    def test_rollback_runs_strict_reverse_order(self):
        ran = []
        ledger = SagaLedger(
            handlers=lambda plan: ran.append(plan.effect_id))
        ledger.commit(charge_plan())
        ledger.commit(reserve_plan())
        report = ledger.rollback(reason="shipment failed")
        self.assertTrue(report.ok)
        self.assertEqual(report.verdict, "compensated")
        self.assertEqual(ran, ["reserve-1", "charge-1"])
        self.assertEqual(report.compensation_order,
                         ("reserve-1", "charge-1"))
        self.assertEqual(ledger.pending_ids, ())

    def test_compensation_failure_is_distinct_and_retryable(self):
        ran = []
        attempts = {"charge-1": 0}

        def handler(plan):
            ran.append(plan.effect_id)
            if plan.effect_id == "charge-1":
                attempts["charge-1"] += 1
                if attempts["charge-1"] == 1:
                    raise RuntimeError("refund gateway down")

        ledger = SagaLedger(handlers=handler)
        ledger.commit(charge_plan())
        ledger.commit(reserve_plan())
        report = ledger.rollback()
        self.assertFalse(report.ok)
        self.assertEqual(report.verdict, "compensation_failed")
        self.assertEqual(report.kinds(), ["compensation_failed"])
        self.assertIn("refund gateway down",
                      report.errors[0].message)
        # The reserve undo still ran, in reverse order, past the
        # failure. Only the failed effect remains owed.
        self.assertEqual(ran, ["reserve-1", "charge-1"])
        self.assertEqual(ledger.pending_ids, ("charge-1",))
        retry = ledger.rollback()
        self.assertTrue(retry.ok)
        self.assertEqual(ran, ["reserve-1", "charge-1", "charge-1"])
        self.assertEqual(ledger.pending_ids, ())

    def test_missing_handler_is_reported_not_swallowed(self):
        ledger = SagaLedger(handlers={})
        ledger.commit(charge_plan())
        report = ledger.rollback()
        self.assertEqual(report.verdict, "compensation_failed")
        self.assertEqual(report.kinds(),
                         ["compensation_handler_missing"])
        self.assertEqual(ledger.pending_ids, ("charge-1",))

    def test_clean_run_runs_zero_compensations(self):
        ran = []
        ledger = SagaLedger(
            handlers=lambda plan: ran.append(plan.effect_id))
        ledger.commit(charge_plan())
        ledger.commit(reserve_plan())
        report = ledger.complete()
        self.assertTrue(report.ok)
        self.assertEqual(report.verdict, "committed")
        self.assertEqual(report.compensation_order, ())
        self.assertEqual(ran, [])
        late = ledger.rollback()
        self.assertFalse(late.ok)
        self.assertEqual(late.kinds(), ["rollback_after_commit"])
        self.assertEqual(ran, [])

    def test_commit_after_complete_refused(self):
        ledger = SagaLedger()
        ledger.commit(charge_plan())
        ledger.complete()
        decision = ledger.commit(reserve_plan())
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "saga_closed")


class TestCheckCompensations(unittest.TestCase):
    def test_clean_committed_run(self):
        charge, reserve = charge_plan(), reserve_plan()
        report = check_compensations(
            [effect(charge, 0), effect(reserve, 1)],
            [charge, reserve], outcome="committed")
        self.assertTrue(report.ok)
        self.assertEqual(report.committed, ("charge-1", "reserve-1"))
        self.assertEqual(report.compensation_order, ())

    def test_rollback_reverse_order_passes(self):
        charge, reserve = charge_plan(), reserve_plan()
        report = check_compensations(
            [effect(charge, 0), effect(reserve, 1), undo(reserve, 2),
             undo(charge, 3)],
            [charge, reserve], outcome="rolled_back")
        self.assertTrue(report.ok)

    def test_out_of_order_named(self):
        charge, reserve = charge_plan(), reserve_plan()
        report = check_compensations(
            [effect(charge, 0), effect(reserve, 1), undo(charge, 2),
             undo(reserve, 3)],
            [charge, reserve], outcome="rolled_back")
        self.assertIn("compensation_out_of_order", report.kinds())

    def test_missing_compensation_run_named(self):
        charge, reserve = charge_plan(), reserve_plan()
        report = check_compensations(
            [effect(charge, 0), effect(reserve, 1), undo(reserve, 2)],
            [charge, reserve], outcome="rolled_back")
        self.assertIn("missing_compensation_run", report.kinds())

    def test_compensation_on_clean_run_named(self):
        charge = charge_plan()
        report = check_compensations(
            [effect(charge, 0), undo(charge, 1)], [charge],
            outcome="committed")
        self.assertIn("compensation_on_clean_run", report.kinds())

    def test_failed_compensation_distinct_and_recovery_info(self):
        charge = charge_plan()
        failed = check_compensations(
            [effect(charge, 0), undo(charge, 1, status="failed")],
            [charge], outcome="rolled_back")
        self.assertFalse(failed.ok)
        self.assertEqual(failed.kinds(), ["compensation_failed"])
        recovered = check_compensations(
            [effect(charge, 0), undo(charge, 1, status="failed"),
             undo(charge, 2)],
            [charge], outcome="rolled_back")
        self.assertTrue(recovered.ok)
        self.assertEqual(recovered.kinds(), ["compensation_recovered"])
        self.assertEqual(recovered.findings[0].severity, "info")

    def test_undeclared_effect_and_duplicate_commit(self):
        charge = charge_plan()
        stray = {"index": 0, "tool": "charge",
                 "args": {"amount": 50, "effect_id": "charge-9"},
                 "status": "accepted"}
        report = check_compensations([stray], [charge],
                                     outcome="committed")
        self.assertIn("undeclared_effect", report.kinds())
        twice = check_compensations(
            [effect(charge, 0), effect(charge, 1)], [charge],
            outcome="committed")
        self.assertIn("duplicate_effect_commit", twice.kinds())

    def test_outcome_inferred_from_trace_status(self):
        charge = charge_plan()
        trace = {"status": "violation",
                 "records": [effect(charge, 0)]}
        report = check_compensations(trace, [charge])
        self.assertEqual(report.outcome, "rolled_back")
        self.assertIn("missing_compensation_run", report.kinds())

    def test_report_serialises(self):
        charge = charge_plan()
        payload = check_compensations(
            [effect(charge, 0)], [charge],
            outcome="committed").to_dict()
        self.assertEqual(payload["verdict"], "ok")
        json.dumps(payload)


class TestRunnerSeededAndCli(unittest.TestCase):
    def test_runner_refuses_undeclared_effect(self):
        def charge(state, i):
            state["charged"] = True
            return StepOutcome(
                state, tool="charge",
                args={"amount": 50, "effect_id": "charge-9"},
                done=True)

        config = LoopConfig(
            trajectory_contracts=[compensation_contract([charge_plan()])])
        result = LoopRunner(config).run(charge, {"charged": False})
        self.assertEqual(result.status, "violation")
        self.assertFalse(result.final_state["charged"])

    def test_runner_accepts_declared_effect(self):
        def charge(state, i):
            state["charged"] = True
            return StepOutcome(
                state, tool="charge",
                args={"amount": 50, "account": "a1",
                      "effect_id": "charge-1"},
                done=True)

        config = LoopConfig(
            trajectory_contracts=[compensation_contract([charge_plan()])])
        result = LoopRunner(config).run(charge, {"charged": False})
        self.assertEqual(result.status, "completed")

    def test_seeded_cases(self):
        result = evaluate_compensations()
        self.assertEqual(result["caught"], 8)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 8)
        self.assertEqual(len(seeded_compensation_cases()), 16)

    def test_cli_compensations_exit_codes(self):
        charge, reserve = charge_plan(), reserve_plan()
        trace = {"records": [effect(charge, 0), effect(reserve, 1),
                             undo(charge, 2), undo(reserve, 3)]}
        plans = {"plans": [charge.to_dict(), reserve.to_dict()]}
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "trace.json"
            plans_path = Path(tmp) / "plans.json"
            trace_path.write_text(json.dumps(trace))
            plans_path.write_text(json.dumps(plans))
            run = subprocess.run(
                [sys.executable, "-m", "agent_loop_contracts",
                 "compensations", str(trace_path), str(plans_path),
                 "--outcome", "rolled_back", "--json"],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertIn("compensation_out_of_order", run.stdout)
            trace["records"] = [effect(charge, 0), effect(reserve, 1),
                                undo(reserve, 2), undo(charge, 3)]
            trace_path.write_text(json.dumps(trace))
            run = subprocess.run(
                [sys.executable, "-m", "agent_loop_contracts",
                 "compensations", str(trace_path), str(plans_path),
                 "--outcome", "rolled_back"],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
