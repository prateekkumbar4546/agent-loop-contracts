import json
import os
import tempfile
import unittest

from agent_loop_contracts import (
    Checkpoint,
    LoopConfig,
    LoopRunner,
    ResumeContract,
    StepOutcome,
    check_resume,
    check_resume_equivalence,
    evaluate_resume,
    resume_contract,
    seeded_resume_cases,
    checkpoint_state_fingerprint,
    verify_checkpoint_chain,
)
from agent_loop_contracts.cli import main as cli_main

STATE = {"balance": 60, "paid": True, "refunded": False, "clock": 100}


def checkpoint(**kw):
    values = {
        "run_id": "order-7",
        "next_step": 2,
        "state": dict(STATE),
        "tokens_spent": 800,
        "cost_spent_usd": 0.8,
        "effect_keys": ("charge-1",),
    }
    values.update(kw)
    return Checkpoint.capture(**values)


def rec(index=2, before=None, after=None, tool="refund", args=None,
        tokens=100, cost=0.1, status="accepted"):
    return {
        "index": index,
        "tool": tool,
        "args": args or {},
        "state_before": dict(STATE) if before is None else before,
        "state_after": (
            dict(STATE, balance=20, refunded=True) if after is None else after
        ),
        "tokens": tokens,
        "cost_usd": cost,
        "status": status,
    }


def contract(cp=None, **kw):
    values = {
        "max_total_tokens": 1000,
        "max_total_cost_usd": 1.0,
        "max_total_steps": 5,
        "volatile_keys": ("clock",),
        "index_mode": "global",
    }
    values.update(kw)
    return resume_contract(cp or checkpoint(), **values)


def kinds(report):
    return [f.kind for f in report.findings]


def before_segment():
    return [
        rec(
            0,
            before={"balance": 100, "paid": False, "refunded": False,
                    "clock": 90},
            after={"balance": 100, "paid": True, "refunded": False,
                   "clock": 95},
            tool="pay",
            args={"idempotency_key": "charge-1"},
            tokens=500,
            cost=0.5,
        ),
        rec(
            1,
            before={"balance": 100, "paid": True, "refunded": False,
                    "clock": 95},
            after=dict(STATE),
            tool="reserve",
            tokens=300,
            cost=0.3,
        ),
    ]


class TestCheckpointConstruction(unittest.TestCase):
    def test_capture_computes_verifying_fingerprint(self):
        cp = checkpoint()
        self.assertTrue(cp.verify())
        self.assertEqual(len(cp.fingerprint), 32)

    def test_state_is_copied_at_capture(self):
        state = dict(STATE)
        cp = checkpoint(state=state)
        state["balance"] = 0
        self.assertEqual(cp.state["balance"], 60)
        self.assertTrue(cp.verify())

    def test_effect_keys_sorted_and_deduped(self):
        cp = checkpoint(effect_keys=["b-key", "a-key", "b-key"])
        self.assertEqual(cp.effect_keys, ("a-key", "b-key"))

    def test_empty_run_id_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint(run_id="")

    def test_negative_next_step_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint(next_step=-1)

    def test_fractional_tokens_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint(tokens_spent=1.5)

    def test_bool_counter_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint(tokens_spent=True)

    def test_non_dict_state_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint(state=[1, 2])

    def test_bad_schema_version_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint(schema_version=0)

    def test_dict_round_trip(self):
        cp = checkpoint()
        loaded = Checkpoint.from_dict(cp.to_dict())
        self.assertEqual(loaded, cp)
        self.assertTrue(loaded.verify())

    def test_from_dict_rejects_unknown_field(self):
        data = dict(checkpoint().to_dict(), surprise=1)
        with self.assertRaises(ValueError):
            Checkpoint.from_dict(data)

    def test_from_dict_rejects_missing_state(self):
        data = checkpoint().to_dict()
        del data["state"]
        with self.assertRaises(ValueError):
            Checkpoint.from_dict(data)

    def test_tampered_state_breaks_verification(self):
        data = dict(checkpoint().to_dict(), state=dict(STATE, balance=100))
        loaded = Checkpoint.from_dict(data)
        self.assertFalse(loaded.verify())

    def test_tampered_counter_breaks_verification(self):
        data = dict(checkpoint().to_dict(), tokens_spent=0)
        self.assertFalse(Checkpoint.from_dict(data).verify())

    def test_tampered_effect_keys_break_verification(self):
        data = dict(checkpoint().to_dict(), effect_keys=[])
        self.assertFalse(Checkpoint.from_dict(data).verify())

    def test_checkpoint_state_fingerprint_ignores_key_order(self):
        self.assertEqual(
            checkpoint_state_fingerprint({"a": 1, "b": 2}),
            checkpoint_state_fingerprint({"b": 2, "a": 1}),
        )

    def test_checkpoint_state_fingerprint_is_type_sensitive(self):
        prints = {
            checkpoint_state_fingerprint({"a": 1}),
            checkpoint_state_fingerprint({"a": 1.0}),
            checkpoint_state_fingerprint({"a": True}),
            checkpoint_state_fingerprint({"a": "1"}),
        }
        self.assertEqual(len(prints), 4)


class TestCaptureAndAdvance(unittest.TestCase):
    def test_from_run_captures_end_of_segment(self):
        cp = Checkpoint.from_run(before_segment(), run_id="order-7")
        self.assertEqual(cp.next_step, 2)
        self.assertEqual(cp.state, STATE)
        self.assertEqual(cp.tokens_spent, 800)
        self.assertAlmostEqual(cp.cost_spent_usd, 0.8)
        self.assertEqual(cp.effect_keys, ("charge-1",))

    def test_from_run_with_no_steps_uses_initial_state(self):
        trace = {"initial_state": {"balance": 5}, "records": []}
        cp = Checkpoint.from_run(trace, run_id="r")
        self.assertEqual(cp.next_step, 0)
        self.assertEqual(cp.state, {"balance": 5})

    def test_from_run_ignores_denied_steps(self):
        records = before_segment() + [rec(2, status="denied", tokens=999)]
        cp = Checkpoint.from_run(records, run_id="order-7")
        self.assertEqual(cp.tokens_spent, 800)
        self.assertEqual(cp.next_step, 2)

    def test_advance_carries_counters_and_chains(self):
        cp = checkpoint()
        nxt = cp.advance([rec()])
        self.assertEqual(nxt.next_step, 3)
        self.assertEqual(nxt.tokens_spent, 900)
        self.assertAlmostEqual(nxt.cost_spent_usd, 0.9)
        self.assertEqual(nxt.previous_fingerprint, cp.fingerprint)
        self.assertTrue(nxt.verify())

    def test_advance_unions_effect_keys(self):
        nxt = checkpoint().advance(
            [rec(args={"idempotency_key": "refund-1"})]
        )
        self.assertEqual(nxt.effect_keys, ("charge-1", "refund-1"))


class TestCheckResume(unittest.TestCase):
    def test_exact_resume_passes_with_totals(self):
        report = check_resume([rec()], [contract()])
        self.assertTrue(report.ok)
        self.assertEqual(report.total_tokens, 900)
        self.assertEqual(report.total_steps, 3)
        self.assertEqual(report.steps_checked, 1)

    def test_bare_checkpoint_grades_in_global_mode(self):
        self.assertTrue(check_resume([rec()], checkpoint()).ok)
        report = check_resume([rec(index=0)], checkpoint())
        self.assertIn("step_replay", kinds(report))

    def test_state_drift_names_keys(self):
        report = check_resume(
            [rec(before=dict(STATE, balance=100, paid=False))], [contract()]
        )
        self.assertIn("state_drift", kinds(report))
        finding = report.by_kind("state_drift")[0]
        self.assertIn("balance", finding.detail)
        self.assertIn("paid", finding.detail)

    def test_missing_and_extra_keys_are_drift(self):
        before = dict(STATE)
        del before["paid"]
        before["surprise"] = 1
        report = check_resume([rec(before=before)], [contract()])
        self.assertIn("state_drift", kinds(report))

    def test_type_change_is_drift(self):
        report = check_resume(
            [rec(before=dict(STATE, paid=1))], [contract()]
        )
        self.assertIn("state_drift", kinds(report))

    def test_volatile_key_may_move(self):
        report = check_resume(
            [rec(before=dict(STATE, clock=9999))], [contract()]
        )
        self.assertTrue(report.ok)

    def test_step_skip_and_replay(self):
        self.assertIn(
            "step_skip", kinds(check_resume([rec(index=4)], [contract()]))
        )
        self.assertIn(
            "step_replay", kinds(check_resume([rec(index=1)], [contract()]))
        )

    def test_local_mode_offsets_runner_indexes(self):
        report = check_resume(
            [rec(index=0)], [contract(index_mode="local")]
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.total_steps, 3)

    def test_index_gap_and_repeat_inside_segment(self):
        gap = check_resume([rec(), rec(index=4)], [contract()])
        self.assertIn("index_gap", kinds(gap))
        repeat = check_resume([rec(), rec(index=2)], [contract()])
        self.assertIn("index_repeat", kinds(repeat))

    def test_state_discontinuity_inside_segment(self):
        second = rec(
            index=3,
            before=dict(STATE, balance=999, refunded=True),
            after=dict(STATE, balance=999, refunded=True),
            tool="notify",
        )
        report = check_resume([rec(), second], [contract()])
        self.assertIn("state_discontinuity", kinds(report))

    def test_effect_replay_and_declared_retry(self):
        replay = rec(tool="charge", args={"idempotency_key": "charge-1"})
        self.assertIn(
            "effect_replay", kinds(check_resume([replay], [contract()]))
        )
        allowed = contract(allow_replay_of=("charge-1",))
        self.assertTrue(check_resume([replay], [allowed]).ok)

    def test_new_effect_key_passes(self):
        step = rec(args={"idempotency_key": "refund-1"})
        self.assertTrue(check_resume([step], [contract()]).ok)

    def test_token_cap_counts_checkpoint_spend(self):
        report = check_resume([rec(tokens=201)], [contract()])
        self.assertIn("budget_overrun_total", kinds(report))
        self.assertTrue(check_resume([rec(tokens=200)], [contract()]).ok)

    def test_cost_and_step_caps_count_checkpoint(self):
        self.assertIn(
            "budget_overrun_total",
            kinds(check_resume([rec(cost=0.21)], [contract()])),
        )
        steps = [rec(index=2 + i, before=dict(STATE), after=dict(STATE),
                     tokens=0, cost=0.0) for i in range(4)]
        report = check_resume(steps, [contract()])
        self.assertIn("budget_overrun_total", kinds(report))
        self.assertEqual(
            report.by_kind("budget_overrun_total")[0].detail, "steps"
        )

    def test_cap_finding_reported_once_at_crossing(self):
        steps = [
            rec(index=2, after=dict(STATE), tokens=250),
            rec(index=3, before=dict(STATE), after=dict(STATE), tokens=150),
        ]
        report = check_resume(steps, [contract()])
        self.assertEqual(len(report.by_kind("budget_overrun_total")), 1)
        self.assertEqual(report.by_kind("budget_overrun_total")[0].step, 2)

    def test_cumulative_reset_and_mismatch(self):
        reset = rec(args={"cumulative_tokens": 100})
        self.assertIn(
            "budget_reset", kinds(check_resume([reset], [contract()]))
        )
        inflated = rec(args={"cumulative_tokens": 5000})
        self.assertIn(
            "counter_mismatch",
            kinds(check_resume([inflated], [contract()])),
        )
        honest = rec(args={"cumulative_tokens": 900,
                           "cumulative_cost_usd": 0.9})
        self.assertTrue(check_resume([honest], [contract()]).ok)

    def test_run_id_mismatch(self):
        report = check_resume(
            [rec(args={"run_id": "order-8"})], [contract()]
        )
        self.assertIn("run_id_mismatch", kinds(report))

    def test_tampered_checkpoint_is_a_finding(self):
        data = dict(checkpoint().to_dict(), tokens_spent=0)
        cp = Checkpoint.from_dict(data)
        report = check_resume([rec()], [contract(cp)])
        self.assertIn("checkpoint_tampered", kinds(report))
        self.assertFalse(report.ok)

    def test_unsupported_schema_is_a_finding(self):
        cp = checkpoint(schema_version=99)
        report = check_resume([rec()], [contract(cp)])
        self.assertIn("unsupported_schema", kinds(report))

    def test_empty_segment_is_info_not_error(self):
        report = check_resume([], [contract()])
        self.assertTrue(report.ok)
        self.assertEqual(kinds(report), ["empty_resume"])

    def test_denied_steps_neither_spend_nor_resume(self):
        denied = rec(before=dict(STATE, balance=100), status="denied",
                     tokens=9999)
        report = check_resume([denied, rec()], [contract()])
        self.assertTrue(report.ok)
        self.assertEqual(report.segment_tokens, 100)

    def test_report_serialises(self):
        data = check_resume([rec()], [contract()]).to_dict()
        self.assertTrue(data["ok"])
        self.assertEqual(data["run_id"], "order-7")
        json.dumps(data)

    def test_contract_dict_round_trip(self):
        spec = contract()
        loaded = ResumeContract.from_dict(spec.to_dict())
        self.assertEqual(loaded.checkpoint, spec.checkpoint)
        self.assertEqual(loaded.max_total_tokens, 1000)
        self.assertEqual(loaded.index_mode, "global")

    def test_bad_index_mode_rejected(self):
        with self.assertRaises(ValueError):
            contract(index_mode="sideways")

    def test_negative_cap_rejected(self):
        with self.assertRaises(ValueError):
            contract(max_total_tokens=-5)


class TestEquivalenceAndChain(unittest.TestCase):
    def test_exact_split_run_passes(self):
        report = check_resume_equivalence(
            before_segment(), checkpoint(), [rec()],
            volatile_keys=("clock",), max_total_tokens=1000,
        )
        self.assertTrue(report.ok, report.summary())

    def test_checkpoint_state_mismatch(self):
        cp = checkpoint(state=dict(STATE, balance=100))
        report = check_resume_equivalence(
            before_segment(), cp, [rec()], volatile_keys=("clock",)
        )
        self.assertIn("checkpoint_state_mismatch", kinds(report))

    def test_checkpoint_counter_mismatch(self):
        cp = checkpoint(tokens_spent=0, cost_spent_usd=0.0)
        report = check_resume_equivalence(
            before_segment(), cp, [rec()], volatile_keys=("clock",)
        )
        self.assertEqual(
            len(report.by_kind("checkpoint_counter_mismatch")), 2
        )

    def test_checkpoint_forgotten_effect(self):
        cp = checkpoint(effect_keys=())
        report = check_resume_equivalence(
            before_segment(), cp, [rec()], volatile_keys=("clock",)
        )
        self.assertIn("checkpoint_effects_missing", kinds(report))

    def test_checkpoint_invented_effect(self):
        cp = checkpoint(effect_keys=("charge-1", "ghost-1"))
        report = check_resume_equivalence(
            before_segment(), cp, [rec()], volatile_keys=("clock",)
        )
        self.assertIn("checkpoint_effects_extra", kinds(report))

    def test_checkpoint_step_mismatch(self):
        cp = checkpoint(next_step=5)
        report = check_resume_equivalence(
            before_segment(), cp, [rec(index=5)],
            volatile_keys=("clock",),
        )
        self.assertIn("checkpoint_step_mismatch", kinds(report))

    def test_valid_chain_passes(self):
        cp = checkpoint()
        report = verify_checkpoint_chain([cp, cp.advance([rec()])])
        self.assertTrue(report.ok, report.summary())

    def test_unlinked_chain_breaks(self):
        report = verify_checkpoint_chain([checkpoint(), checkpoint()])
        self.assertIn("chain_break", kinds(report))

    def test_chain_counters_going_backwards_break(self):
        cp = checkpoint()
        backwards = Checkpoint.capture(
            run_id="order-7", next_step=3, state=dict(STATE),
            tokens_spent=10, effect_keys=("charge-1",),
            previous_fingerprint=cp.fingerprint,
        )
        report = verify_checkpoint_chain([cp, backwards])
        self.assertIn("chain_break", kinds(report))

    def test_chain_forgotten_effect_breaks(self):
        cp = checkpoint()
        forgetful = Checkpoint.capture(
            run_id="order-7", next_step=3, state=dict(STATE),
            tokens_spent=900, effect_keys=(),
            previous_fingerprint=cp.fingerprint,
        )
        report = verify_checkpoint_chain([cp, forgetful])
        self.assertIn("chain_break", kinds(report))

    def test_empty_chain_is_info(self):
        report = verify_checkpoint_chain([])
        self.assertTrue(report.ok)
        self.assertEqual(kinds(report), ["empty_chain"])


class TestRunnerAndSeeded(unittest.TestCase):
    def test_runner_rolls_back_drifted_resume(self):
        def refund(state, i):
            state["balance"] -= 80
            state["refunded"] = True
            return StepOutcome(state, tool="refund", tokens=100, done=True)

        config = LoopConfig(
            trajectory_contracts=[
                resume_contract(
                    checkpoint(), max_total_tokens=1000,
                    volatile_keys=("clock",),
                )
            ]
        )
        drifted = dict(STATE, balance=100)
        result = LoopRunner(config).run(refund, drifted)
        self.assertEqual(result.status, "violation")
        self.assertFalse(result.final_state["refunded"])

    def test_runner_accepts_exact_resume(self):
        def refund(state, i):
            state["balance"] -= 40
            state["refunded"] = True
            return StepOutcome(state, tool="refund", tokens=100, done=True)

        config = LoopConfig(
            trajectory_contracts=[
                resume_contract(
                    checkpoint(), max_total_tokens=1000,
                    volatile_keys=("clock",),
                )
            ]
        )
        result = LoopRunner(config).run(refund, dict(STATE))
        self.assertEqual(result.status, "completed")
        self.assertTrue(result.final_state["refunded"])

    def test_runner_enforces_whole_run_token_cap(self):
        def spend(state, i):
            return StepOutcome(state, tool="search", tokens=201, done=True)

        config = LoopConfig(
            trajectory_contracts=[
                resume_contract(checkpoint(), max_total_tokens=1000)
            ]
        )
        result = LoopRunner(config).run(spend, dict(STATE))
        self.assertEqual(result.status, "violation")

    def test_seeded_cases_all_behave(self):
        result = evaluate_resume()
        self.assertEqual(result["planted_detected"], result["planted_total"])
        self.assertEqual(result["clean_false_positives"], 0)
        self.assertEqual(result["planted_total"], 12)
        self.assertEqual(result["clean_total"], 12)
        self.assertEqual(len(seeded_resume_cases()), 24)


class TestCli(unittest.TestCase):
    def _write(self, directory, name, payload):
        path = os.path.join(directory, name)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        return path

    def test_resume_command_clean_and_drifted(self):
        with tempfile.TemporaryDirectory() as directory:
            cp_path = self._write(
                directory, "checkpoint.json", checkpoint().to_dict()
            )
            clean = self._write(
                directory, "trace.json", {"records": [rec()]}
            )
            drifted = self._write(
                directory, "drifted.json",
                {"records": [rec(before=dict(STATE, balance=100))]},
            )
            self.assertEqual(
                cli_main(["resume", cp_path, clean,
                          "--volatile-keys", "clock",
                          "--max-total-tokens", "1000"]),
                0,
            )
            self.assertEqual(
                cli_main(["resume", cp_path, drifted,
                          "--volatile-keys", "clock", "--json"]),
                1,
            )

    def test_checkpoint_command_captures_from_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = self._write(
                directory, "trace.json",
                {"initial_state": {}, "records": before_segment()},
            )
            out = os.path.join(directory, "checkpoint.json")
            self.assertEqual(
                cli_main(["checkpoint", trace, "--run-id", "order-7",
                          "--out", out]),
                0,
            )
            with open(out, encoding="utf-8") as handle:
                cp = Checkpoint.from_dict(json.load(handle))
            self.assertEqual(cp.next_step, 2)
            self.assertTrue(cp.verify())


if __name__ == "__main__":
    unittest.main()
