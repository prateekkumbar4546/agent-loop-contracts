import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from agent_loop_contracts.cli import main as cli_main
from agent_loop_contracts import (
    LoopConfig,
    LoopRunner,
    StepOutcome,
    effect_fingerprint,
    effect_ledger,
    evaluate_idempotency,
    exactly_once,
    idempotent_effects,
    replay_safety,
    seeded_idempotency_cases,
)


def record(step, tool, args, status="accepted"):
    return {
        "index": step,
        "tool": tool,
        "args": args,
        "status": status,
        "state_before": {},
        "state_after": {},
        "tokens": 0,
        "cost_usd": 0.0,
    }


CHARGE = {"amount": 50, "currency": "USD", "idempotency_key": "pay-1"}


class TestFingerprint(unittest.TestCase):
    def test_dict_order_does_not_matter(self):
        a = effect_fingerprint("charge", {"amount": 50, "meta": {"a": 1, "b": 2}})
        b = effect_fingerprint("charge", {"meta": {"b": 2, "a": 1}, "amount": 50})
        self.assertEqual(a, b)

    def test_key_field_excluded(self):
        a = effect_fingerprint("charge", dict(CHARGE))
        b = effect_fingerprint(
            "charge", {"amount": 50, "currency": "USD", "idempotency_key": "x"}
        )
        self.assertEqual(a, b)

    def test_ignore_fields_excluded(self):
        a = effect_fingerprint(
            "charge", {"amount": 50, "attempt": 1}, ignore_fields=["attempt"]
        )
        b = effect_fingerprint(
            "charge", {"amount": 50, "attempt": 2}, ignore_fields=["attempt"]
        )
        self.assertEqual(a, b)

    def test_types_are_distinct(self):
        values = [1, 1.0, True, "1", None]
        prints = {effect_fingerprint("t", {"v": v}) for v in values}
        self.assertEqual(len(prints), len(values))

    def test_tool_matters(self):
        self.assertNotEqual(
            effect_fingerprint("charge", {"amount": 50}),
            effect_fingerprint("refund", {"amount": 50}),
        )

    def test_list_and_tuple_match(self):
        self.assertEqual(
            effect_fingerprint("t", {"v": [1, 2]}),
            effect_fingerprint("t", {"v": (1, 2)}),
        )


class TestLedger(unittest.TestCase):
    def test_duplicate_same_key_not_key_aware(self):
        ledger = effect_ledger(
            [record(0, "charge", dict(CHARGE)), record(1, "charge", dict(CHARGE))],
            tools=["charge"],
        )
        self.assertFalse(ledger.ok)
        self.assertEqual(ledger.kinds(), ["duplicate_effect"])
        self.assertEqual(ledger.findings[0].first_step_index, 0)
        self.assertEqual(ledger.findings[0].step_index, 1)
        self.assertEqual(ledger.effects_checked, 2)

    def test_key_aware_retry_is_safe(self):
        ledger = effect_ledger(
            [record(0, "charge", dict(CHARGE)), record(1, "charge", dict(CHARGE))],
            tools=["charge"],
            key_aware_tools=["charge"],
        )
        self.assertTrue(ledger.ok)
        self.assertEqual(ledger.kinds(), ["safe_retry"])
        self.assertEqual(len(ledger.safe_retries), 1)

    def test_key_reuse_conflict_even_when_key_aware(self):
        other = {"amount": 75, "currency": "USD", "idempotency_key": "pay-1"}
        ledger = effect_ledger(
            [record(0, "charge", dict(CHARGE)), record(1, "charge", other)],
            tools=["charge"],
            key_aware_tools=["charge"],
        )
        self.assertFalse(ledger.ok)
        self.assertEqual(ledger.kinds(), ["key_reuse_conflict"])

    def test_distinct_keys_same_args_pass(self):
        other = {"amount": 50, "currency": "USD", "idempotency_key": "pay-2"}
        ledger = effect_ledger(
            [record(0, "charge", dict(CHARGE)), record(1, "charge", other)],
            tools=["charge"],
            require_key=True,
        )
        self.assertTrue(ledger.ok)
        self.assertEqual(ledger.findings, [])

    def test_duplicate_args_no_key(self):
        ledger = effect_ledger(
            [record(0, "send_email", {"to": "a", "body": "hi"}),
             record(1, "send_email", {"body": "hi", "to": "a"})],
            tools=["send_email"],
        )
        self.assertEqual(ledger.kinds(), ["duplicate_args"])
        self.assertFalse(ledger.ok)

    def test_duplicate_args_warn_and_ignore(self):
        records = [record(0, "charge", {"amount": 50}),
                   record(1, "charge", {"amount": 50})]
        warn = effect_ledger(records, tools=["charge"], duplicate_args="warn")
        self.assertTrue(warn.ok)
        self.assertEqual(len(warn.warnings), 1)
        ignored = effect_ledger(
            records, tools=["charge"], duplicate_args="ignore"
        )
        self.assertEqual(ignored.findings, [])

    def test_missing_key_required(self):
        ledger = effect_ledger(
            [record(0, "charge", {"amount": 50})],
            tools=["charge"],
            require_key=True,
        )
        self.assertEqual(ledger.kinds(), ["missing_key"])

    def test_require_key_per_tool(self):
        ledger = effect_ledger(
            [record(0, "charge", {"amount": 50}),
             record(1, "ship", {"order": "o-1"})],
            tools=["charge", "ship"],
            require_key=["charge"],
        )
        self.assertEqual(ledger.kinds(), ["missing_key"])
        self.assertEqual(ledger.findings[0].tool, "charge")

    def test_ungraded_tools_skipped(self):
        ledger = effect_ledger(
            [record(0, "search", {"q": "x"}), record(1, "search", {"q": "x"})],
            tools=["charge"],
        )
        self.assertTrue(ledger.ok)
        self.assertEqual(ledger.effects_checked, 0)

    def test_default_grades_all_but_repair(self):
        ledger = effect_ledger(
            [record(0, "repair", {}), record(1, "repair", {}),
             record(2, "charge", {"amount": 50}),
             record(3, "charge", {"amount": 50})]
        )
        self.assertEqual(ledger.effects_checked, 2)
        self.assertEqual(ledger.kinds(), ["duplicate_args"])

    def test_denied_and_violated_excluded_by_default(self):
        for status in ("denied", "violated", "error"):
            ledger = effect_ledger(
                [record(0, "charge", dict(CHARGE)),
                 record(1, "charge", dict(CHARGE), status=status)],
                tools=["charge"],
            )
            self.assertTrue(ledger.ok, status)
            self.assertEqual(ledger.effects_checked, 1, status)

    def test_include_statuses_overrides(self):
        ledger = effect_ledger(
            [record(0, "charge", dict(CHARGE)),
             record(1, "charge", dict(CHARGE), status="violated")],
            tools=["charge"],
            include_statuses=["accepted", "violated"],
        )
        self.assertEqual(ledger.kinds(), ["duplicate_effect"])

    def test_raw_records_without_status_counted(self):
        raw = [
            {"tool": "charge", "args": dict(CHARGE)},
            {"tool": "charge", "args": dict(CHARGE)},
        ]
        ledger = effect_ledger(raw, tools=["charge"])
        self.assertEqual(ledger.kinds(), ["duplicate_effect"])
        self.assertEqual(ledger.findings[0].step_index, 1)

    def test_trace_dict_and_json_round_trip(self):
        trace = {"records": [record(0, "charge", dict(CHARGE)),
                             record(1, "charge", dict(CHARGE))]}
        ledger = effect_ledger(trace, tools=["charge"])
        self.assertFalse(ledger.ok)
        json.dumps(ledger.to_dict())
        self.assertIn("duplicate_effect", ledger.summary())

    def test_bad_duplicate_args_mode(self):
        with self.assertRaises(ValueError):
            effect_ledger([], duplicate_args="shrug")

    def test_trace_without_records_raises(self):
        with self.assertRaises(ValueError):
            effect_ledger({"nope": []})


class TestReplaySafety(unittest.TestCase):
    def test_keyed_key_aware_is_replay_safe(self):
        ledger = replay_safety(
            [record(0, "charge", dict(CHARGE)), record(1, "charge", dict(CHARGE))],
            tools=["charge"],
            key_aware_tools=["charge"],
        )
        self.assertTrue(ledger.replay_safe)
        self.assertTrue(ledger.ok)

    def test_unkeyed_effect_not_replay_safe(self):
        ledger = replay_safety(
            [record(0, "charge", {"amount": 50})],
            tools=["charge"],
            key_aware_tools=["charge"],
        )
        self.assertFalse(ledger.replay_safe)
        self.assertIn("missing_key", ledger.kinds())

    def test_keyed_but_not_key_aware_not_replay_safe(self):
        ledger = replay_safety(
            [record(0, "charge", dict(CHARGE))], tools=["charge"]
        )
        self.assertFalse(ledger.replay_safe)
        self.assertEqual(ledger.kinds(), ["key_not_honoured"])

    def test_no_effects_is_replay_safe(self):
        ledger = replay_safety(
            [record(0, "search", {"q": "x"})], tools=["charge"]
        )
        self.assertTrue(ledger.replay_safe)
        self.assertEqual(ledger.effects_checked, 0)


class TestRunnerIntegration(unittest.TestCase):
    def double_charge(self, state, i):
        state["charges"] = state.get("charges", 0) + 1
        return StepOutcome(
            state, tool="charge", args=dict(CHARGE), done=i >= 1
        )

    def test_duplicate_charge_rolls_back(self):
        config = LoopConfig(
            trajectory_contracts=[exactly_once("charge")]
        )
        result = LoopRunner(config).run(self.double_charge, {"charges": 0})
        self.assertEqual(result.status, "violation")
        self.assertEqual(result.final_state["charges"], 1)
        self.assertTrue(result.rollback_verified)
        self.assertIn("exactly_once(charge)",
                      [v.contract for v in result.violations])

    def test_key_aware_retry_completes(self):
        config = LoopConfig(
            trajectory_contracts=[exactly_once("charge", key_aware=True)]
        )
        result = LoopRunner(config).run(self.double_charge, {"charges": 0})
        self.assertEqual(result.status, "completed")

    def test_missing_key_fails_run(self):
        def unkeyed(state, i):
            return StepOutcome(
                state, tool="charge", args={"amount": 50}, done=True
            )

        config = LoopConfig(trajectory_contracts=[exactly_once("charge")])
        result = LoopRunner(config).run(unkeyed, {})
        self.assertEqual(result.status, "violation")
        self.assertIn("without a idempotency_key",
                      result.violations[0].message)

    def test_distinct_charges_complete(self):
        def two_charges(state, i):
            args = {"amount": 50, "idempotency_key": "pay-%d" % i}
            return StepOutcome(state, tool="charge", args=args, done=i >= 1)

        config = LoopConfig(
            trajectory_contracts=[idempotent_effects(["charge"],
                                                     require_key=True)]
        )
        result = LoopRunner(config).run(two_charges, {})
        self.assertEqual(result.status, "completed")

    def test_ledger_grades_run_result(self):
        config = LoopConfig(
            trajectory_contracts=[exactly_once("charge", key_aware=True)]
        )
        result = LoopRunner(config).run(self.double_charge, {"charges": 0})
        ledger = effect_ledger(
            result, tools=["charge"], key_aware_tools=["charge"]
        )
        self.assertTrue(ledger.ok)
        self.assertEqual(ledger.kinds(), ["safe_retry"])


class TestSeededEval(unittest.TestCase):
    def test_seeded_cases_all_correct(self):
        report = evaluate_idempotency(seeded_idempotency_cases())
        self.assertEqual(report["faulty"], 8)
        self.assertEqual(report["clean"], 8)
        self.assertEqual(report["detected"], 8)
        self.assertEqual(report["missed"], 0)
        self.assertEqual(report["false_positives"], 0)
        self.assertEqual(report["detection_rate"], 1.0)
        self.assertEqual(report["false_positive_rate"], 0.0)

    def test_evaluate_counts_misses_and_false_positives(self):
        cases = [
            {"name": "missed", "expect_violation": True,
             "tools": ["charge"],
             "records": [record(0, "charge", {"amount": 50})]},
            {"name": "false alarm", "expect_violation": False,
             "tools": ["charge"],
             "records": [record(0, "charge", {"amount": 50}),
                         record(1, "charge", {"amount": 50})]},
        ]
        report = evaluate_idempotency(cases)
        self.assertEqual(report["missed"], 1)
        self.assertEqual(report["false_positives"], 1)


class TestCliEffects(unittest.TestCase):
    def run_cli(self, records, extra):
        trace = {"records": records}
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False
        ) as handle:
            json.dump(trace, handle)
            path = handle.name
        try:
            out = io.StringIO()
            with redirect_stdout(out):
                code = cli_main(["effects", path] + extra)
            return code, out.getvalue()
        finally:
            os.unlink(path)

    def test_effects_command_flags_duplicate(self):
        code, out = self.run_cli(
            [record(0, "charge", dict(CHARGE)),
             record(1, "charge", dict(CHARGE))],
            ["--tools", "charge"],
        )
        self.assertEqual(code, 1)
        self.assertIn("duplicate_effect", out)

    def test_effects_command_replay_safe_json(self):
        code, out = self.run_cli(
            [record(0, "charge", dict(CHARGE))],
            ["--tools", "charge", "--key-aware", "charge",
             "--replay", "--json"],
        )
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["replay_safe"])


if __name__ == "__main__":
    unittest.main()
