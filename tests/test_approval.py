import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_loop_contracts import (
    ApprovalGrant,
    ApprovalLedger,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    action_fingerprint,
    approval_contract,
    check_approvals,
    evaluate_approvals,
    issue_approval,
    seeded_approval_cases,
)


def record(tool="charge", args=None, index=0, state_before=None,
           status="accepted"):
    return {"index": index, "tool": tool,
            "args": {"amount": 50, "account": "a1"} if args is None else args,
            "state_before": state_before or {}, "status": status}


def grant(**kw):
    kw.setdefault("requester", "loop")
    kw.setdefault("approval_id", "appr-1")
    return issue_approval("manager", "charge",
                          {"amount": 50, "account": "a1"}, **kw)


class TestIssueApproval(unittest.TestCase):
    def test_exact_action_passes_and_spends_once(self):
        report = check_approvals([record()], [grant()])
        self.assertTrue(report.ok)
        self.assertEqual(report.uses, {"appr-1": 1})
        self.assertEqual(report.protected_checked, 1)

    def test_self_approval_rejected_at_issue(self):
        with self.assertRaises(ValueError):
            issue_approval("loop", "charge", {}, requester="loop")

    def test_bound_key_missing_from_issue_state(self):
        with self.assertRaises(ValueError):
            grant(state={}, bound_keys=["balance"])

    def test_ttl_and_expiry_conflict(self):
        with self.assertRaises(ValueError):
            grant(ttl_steps=2, expires_step=2)

    def test_derived_id_is_deterministic(self):
        one = issue_approval("manager", "charge", {"amount": 50})
        two = issue_approval("manager", "charge", {"amount": 50})
        self.assertEqual(one.approval_id, two.approval_id)

    def test_serialisation_round_trip_and_tamper(self):
        original = grant(state={"balance": 100}, bound_keys=["balance"],
                         ttl_steps=3)
        restored = ApprovalGrant.from_dict(
            json.loads(json.dumps(original.to_dict())))
        self.assertEqual(restored.fingerprint, original.fingerprint)
        tampered = dict(original.to_dict(), max_uses=9)
        with self.assertRaises(ValueError):
            ApprovalGrant.from_dict(tampered)
        unknown = dict(original.to_dict(), note="extra")
        with self.assertRaises(ValueError):
            ApprovalGrant.from_dict(unknown)

    def test_fingerprint_is_type_sensitive(self):
        prints = {action_fingerprint("charge", {"amount": value})
                  for value in (50, 50.0, True, "50")}
        self.assertEqual(len(prints), 4)
        self.assertEqual(
            action_fingerprint("charge", {"a": 1, "b": 2}),
            action_fingerprint("charge", {"b": 2, "a": 1}))


class TestCheckApprovals(unittest.TestCase):
    def test_unapproved_protected_tool(self):
        report = check_approvals([record()], [],
                                 protected_tools=["charge"])
        self.assertFalse(report.ok)
        self.assertEqual(report.kinds(), ["unapproved_tool"])

    def test_amount_change_is_action_mismatch_naming_key(self):
        report = check_approvals(
            [record(args={"amount": 500, "account": "a1"})], [grant()])
        self.assertIn("action_mismatch", report.kinds())
        self.assertIn("amount", report.errors[0].message)

    def test_type_change_is_mismatch(self):
        report = check_approvals(
            [record(args={"amount": "50", "account": "a1"})], [grant()])
        self.assertIn("action_mismatch", report.kinds())

    def test_reuse_after_single_use(self):
        report = check_approvals([record(index=0), record(index=1)],
                                 [grant()])
        self.assertIn("approval_reuse", report.kinds())
        self.assertEqual(report.uses["appr-1"], 1)

    def test_expiry_boundary_and_after(self):
        approval = grant(issued_step=1, ttl_steps=3)
        self.assertTrue(check_approvals([record(index=4)],
                                        [approval]).ok)
        late = check_approvals([record(index=5)], [approval])
        self.assertIn("expired_approval", late.kinds())
        early = check_approvals([record(index=0)], [approval])
        self.assertIn("approval_not_yet_valid", early.kinds())

    def test_state_drift_and_missing_state_fail_closed(self):
        approval = grant(state={"balance": 100}, bound_keys=["balance"])
        drift = check_approvals(
            [record(state_before={"balance": 20})], [approval])
        self.assertIn("state_drift", drift.kinds())
        missing = check_approvals([record(state_before={})], [approval])
        self.assertIn("state_drift", missing.kinds())
        holds = check_approvals(
            [record(state_before={"balance": 100, "note": "new"})],
            [approval])
        self.assertTrue(holds.ok)

    def test_unused_approval_is_info_not_error(self):
        report = check_approvals(
            [record(tool="search", args={"query": "x"})], [grant()])
        self.assertTrue(report.ok)
        self.assertEqual(report.kinds(), ["unused_approval"])
        self.assertEqual(report.findings[0].severity, "info")

    def test_violated_steps_excluded_by_default(self):
        report = check_approvals(
            [record(status="violated")], [],
            protected_tools=["charge"])
        self.assertTrue(report.ok)
        included = check_approvals(
            [record(status="violated")], [],
            protected_tools=["charge"],
            include_statuses=("accepted", "violated"))
        self.assertFalse(included.ok)

    def test_duplicate_id_does_not_double_uses(self):
        report = check_approvals([record(index=0), record(index=1)],
                                 [grant(), grant()])
        self.assertIn("duplicate_approval_id", report.kinds())
        self.assertIn("approval_reuse", report.kinds())

    def test_report_serialises(self):
        payload = check_approvals([record()], [grant()]).to_dict()
        self.assertEqual(payload["verdict"], "ok")
        json.dumps(payload)


class TestLedgerAndRunner(unittest.TestCase):
    def test_authorize_consumes_only_on_allow(self):
        ledger = ApprovalLedger([grant()])
        refused = ledger.authorize(
            "charge", {"amount": 500, "account": "a1"}, step_index=0)
        self.assertFalse(refused.allowed)
        self.assertEqual(refused.kind, "action_mismatch")
        allowed = ledger.authorize(
            "charge", {"amount": 50, "account": "a1"}, step_index=1)
        self.assertTrue(allowed.allowed)
        again = ledger.authorize(
            "charge", {"amount": 50, "account": "a1"}, step_index=2)
        self.assertFalse(again.allowed)
        self.assertEqual(again.kind, "approval_reuse")

    def test_authorize_unprotected_tool_passes(self):
        ledger = ApprovalLedger([grant()])
        decision = ledger.authorize("search", {"query": "x"})
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kind, "not_protected")

    def test_runner_refuses_unapproved_charge(self):
        def charge(state, i):
            state["charged"] = True
            return StepOutcome(
                state, tool="charge",
                args={"amount": 500, "account": "a1"}, done=True)

        config = LoopConfig(
            trajectory_contracts=[approval_contract([grant()])])
        result = LoopRunner(config).run(charge, {"charged": False})
        self.assertEqual(result.status, "violation")
        self.assertFalse(result.final_state["charged"])

    def test_runner_accepts_approved_charge(self):
        def charge(state, i):
            state["charged"] = True
            return StepOutcome(
                state, tool="charge",
                args={"amount": 50, "account": "a1"}, done=True)

        config = LoopConfig(
            trajectory_contracts=[approval_contract([grant()])])
        result = LoopRunner(config).run(charge, {"charged": False})
        self.assertEqual(result.status, "completed")


class TestSeededAndCli(unittest.TestCase):
    def test_seeded_cases(self):
        result = evaluate_approvals()
        self.assertEqual(result["caught"], 8)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 8)
        self.assertEqual(len(seeded_approval_cases()), 16)

    def test_cli_approvals_exit_codes(self):
        trace = {"records": [record(args={"amount": 500,
                                          "account": "a1"})]}
        approvals = {"approvals": [grant().to_dict()]}
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "trace.json"
            approvals_path = Path(tmp) / "approvals.json"
            trace_path.write_text(json.dumps(trace))
            approvals_path.write_text(json.dumps(approvals))
            run = subprocess.run(
                [sys.executable, "-m", "agent_loop_contracts",
                 "approvals", str(trace_path), str(approvals_path),
                 "--json"],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertIn("action_mismatch", run.stdout)
            trace["records"] = [record()]
            trace_path.write_text(json.dumps(trace))
            run = subprocess.run(
                [sys.executable, "-m", "agent_loop_contracts",
                 "approvals", str(trace_path), str(approvals_path)],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
