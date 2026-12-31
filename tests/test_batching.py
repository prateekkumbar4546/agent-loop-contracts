import unittest

from agent_loop_contracts import (
    BatchingLedger,
    BatchingPolicy,
    batching_contract,
    check_batching,
    evaluate_batching,
    seeded_batching_cases,
)


def policy(**overrides):
    kwargs = {
        "max_running": 2,
        "max_batched_tokens": 16,
        "max_wait_steps": 4,
        "max_bypass": 0,
        "require_work_conserving": True,
        "chunked_prefill": True,
        "preemption_mode": "recompute",
        "require_preempted_first": True,
        "max_preemptions_per_request": 2,
        "model_version": "model-v3",
    }
    kwargs.update(overrides)
    return BatchingPolicy(**kwargs)


def prefill(rid, tokens):
    return {"request_id": rid, "phase": "prefill",
            "tokens": tokens}


def decode(rid, tokens=1):
    return {"request_id": rid, "phase": "decode",
            "tokens": tokens}


def arrive(gate, rid, at=0, prompt=4, **extra):
    extra.setdefault("model_version", "model-v3")
    return gate.verify_arrival(rid, at, prompt, **extra)


def step(gate, at, scheduled, **extra):
    extra.setdefault("model_version", "model-v3")
    return gate.verify_step(at, scheduled, **extra)


def two_running(gate):
    arrive(gate, "req-a", prompt=8)
    arrive(gate, "req-b", prompt=8)
    return step(gate, 0, [prefill("req-a", 8),
                          prefill("req-b", 8)])


def kinds(decision):
    return [f.kind for f in decision.findings]


class PolicyTests(unittest.TestCase):
    def test_policy_round_trip(self):
        pol = policy(max_bypass=1,
                     preemption_mode="swap")
        again = BatchingPolicy.from_dict(pol.to_dict())
        self.assertEqual(again, pol)

    def test_policy_fingerprint_mismatch(self):
        data = policy().to_dict()
        data["max_running"] = 99
        with self.assertRaises(ValueError):
            BatchingPolicy.from_dict(data)

    def test_policy_unknown_field(self):
        data = policy().to_dict()
        data["priority"] = "high"
        with self.assertRaises(ValueError):
            BatchingPolicy.from_dict(data)

    def test_policy_needs_caps(self):
        with self.assertRaises(ValueError):
            BatchingPolicy.from_dict(
                {"max_batched_tokens": 16})
        with self.assertRaises(ValueError):
            BatchingPolicy(max_running=0,
                           max_batched_tokens=16)
        with self.assertRaises(ValueError):
            BatchingPolicy(max_running=2,
                           max_batched_tokens=0)

    def test_policy_rejects_bad_switches(self):
        with self.assertRaises(ValueError):
            policy(preemption_mode="drop")
        with self.assertRaises(ValueError):
            policy(max_bypass=-1)
        with self.assertRaises(ValueError):
            policy(max_wait_steps=-1)
        with self.assertRaises(ValueError):
            policy(require_work_conserving="yes")


class CapacityTests(unittest.TestCase):
    def test_faithful_batch_accepted(self):
        gate = BatchingLedger(policy())
        decision = two_running(gate)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.running, 2)
        self.assertEqual(decision.batched_tokens, 16)
        self.assertEqual(decision.admitted, 2)
        decision = step(
            gate, 1, [decode("req-a"), decode("req-b")],
            claimed_running=2, claimed_batched_tokens=2)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.decode_tokens, 2)

    def test_capacity_exceeded(self):
        gate = BatchingLedger(policy())
        for rid in ("req-a", "req-b", "req-c"):
            arrive(gate, rid)
        decision = step(gate, 0, [prefill("req-a", 4),
                                  prefill("req-b", 4),
                                  prefill("req-c", 4)])
        self.assertFalse(decision.allowed)
        self.assertIn("batch_capacity_exceeded",
                      kinds(decision))

    def test_token_budget_exceeded(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a", prompt=8)
        arrive(gate, "req-b", prompt=9)
        decision = step(gate, 0, [prefill("req-a", 8),
                                  prefill("req-b", 9)])
        self.assertFalse(decision.allowed)
        self.assertIn("token_budget_exceeded",
                      kinds(decision))

    def test_claimed_stats_mismatch(self):
        gate = BatchingLedger(policy())
        two_running(gate)
        decision = step(
            gate, 1, [decode("req-a"), decode("req-b")],
            claimed_batched_tokens=16)
        self.assertFalse(decision.allowed)
        self.assertIn("claimed_batch_stats_mismatch",
                      kinds(decision))

    def test_duplicate_scheduled(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a")
        decision = step(gate, 0, [prefill("req-a", 4),
                                  prefill("req-a", 4)])
        self.assertIn("duplicate_scheduled_request",
                      kinds(decision))

    def test_invalid_phase_and_tokens(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a")
        decision = step(gate, 0, [{"request_id": "req-a",
                                   "phase": "sample",
                                   "tokens": 1}])
        self.assertIn("invalid_phase", kinds(decision))
        decision = step(gate, 1, [prefill("req-a", 0)])
        self.assertIn("invalid_scheduled_tokens",
                      kinds(decision))

    def test_decode_tokens_invalid(self):
        gate = BatchingLedger(policy())
        two_running(gate)
        decision = step(gate, 1, [decode("req-a", 2),
                                  decode("req-b")])
        self.assertIn("decode_tokens_invalid",
                      kinds(decision))


class FairnessTests(unittest.TestCase):
    def test_bypass_refused_at_zero(self):
        gate = BatchingLedger(policy())
        for rid in ("req-a", "req-b", "req-c"):
            arrive(gate, rid)
        decision = step(gate, 0, [prefill("req-b", 4),
                                  prefill("req-c", 4)])
        self.assertFalse(decision.allowed)
        self.assertIn("admission_bypass_exceeded",
                      kinds(decision))

    def test_bypass_within_allowance(self):
        gate = BatchingLedger(policy(
            chunked_prefill=False, max_bypass=1))
        arrive(gate, "req-x", prompt=12)
        arrive(gate, "req-a", prompt=12)
        arrive(gate, "req-b", prompt=4)
        self.assertTrue(step(
            gate, 0, [prefill("req-x", 12)]).allowed)
        self.assertTrue(step(
            gate, 1, [decode("req-x"),
                      prefill("req-b", 4)]).allowed)

    def test_bypass_counts_across_steps(self):
        gate = BatchingLedger(policy(max_bypass=2))
        for rid in ("req-a", "req-b", "req-c",
                    "req-d"):
            arrive(gate, rid)
        # Two later admissions bypass req-a twice,
        # exactly at the declared bound.
        self.assertTrue(step(
            gate, 0, [prefill("req-b", 4),
                      prefill("req-c", 4)]).allowed)
        decision = step(
            gate, 1, [decode("req-b"), decode("req-c")],
            finished=[{"request_id": "req-b",
                       "output_tokens": 1},
                      {"request_id": "req-c",
                       "output_tokens": 1}])
        self.assertTrue(decision.allowed)
        # A third later admission passes the bound.
        decision = step(gate, 2, [prefill("req-d", 4)])
        self.assertFalse(decision.allowed)
        self.assertIn("admission_bypass_exceeded",
                      kinds(decision))

    def test_starvation_bound(self):
        gate = BatchingLedger(policy(max_wait_steps=2))
        two_running(gate)
        arrive(gate, "req-c")
        self.assertTrue(step(
            gate, 1, [decode("req-a"),
                      decode("req-b")]).allowed)
        self.assertTrue(step(
            gate, 2, [decode("req-a"),
                      decode("req-b")]).allowed)
        decision = step(gate, 3, [decode("req-a"),
                                  decode("req-b")])
        self.assertFalse(decision.allowed)
        self.assertIn("starvation_bound_exceeded",
                      kinds(decision))

    def test_wait_exactly_at_bound_admitted(self):
        gate = BatchingLedger(policy())
        two_running(gate)
        arrive(gate, "req-c")
        step(gate, 1, [decode("req-a"), decode("req-b")])
        step(gate, 2, [decode("req-a"), decode("req-b")],
             finished=[{"request_id": "req-a",
                        "output_tokens": 2},
                       {"request_id": "req-b",
                        "output_tokens": 2}])
        decision = step(gate, 4, [prefill("req-c", 4)])
        self.assertTrue(decision.allowed)

    def test_idle_slot_refused(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a")
        arrive(gate, "req-b")
        decision = step(gate, 0, [prefill("req-a", 4)])
        self.assertFalse(decision.allowed)
        self.assertIn("idle_capacity_with_waiting",
                      kinds(decision))

    def test_head_that_does_not_fit_may_block(self):
        gate = BatchingLedger(policy(
            chunked_prefill=False, max_bypass=1))
        arrive(gate, "req-x", prompt=12)
        arrive(gate, "req-a", prompt=12)
        decision = step(gate, 0, [prefill("req-x", 12)])
        self.assertTrue(decision.allowed)

    def test_undeclared_fairness_not_judged(self):
        gate = BatchingLedger(BatchingPolicy(
            max_running=2, max_batched_tokens=16))
        gate.verify_arrival("req-a", 0, 4)
        gate.verify_arrival("req-b", 0, 4)
        decision = gate.verify_step(
            9, [prefill("req-b", 4)])
        self.assertTrue(decision.allowed)


class PrefillDecodeTests(unittest.TestCase):
    def test_chunked_prefill(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a", prompt=12)
        self.assertTrue(step(
            gate, 0, [prefill("req-a", 8)]).allowed)
        decision = step(gate, 1, [decode("req-a")])
        self.assertIn("decode_before_prefill_complete",
                      kinds(decision))
        self.assertTrue(step(
            gate, 1, [prefill("req-a", 4)]).allowed)
        self.assertTrue(step(
            gate, 2, [decode("req-a")]).allowed)

    def test_partial_prefill_undeclared(self):
        gate = BatchingLedger(policy(
            chunked_prefill=False))
        arrive(gate, "req-a", prompt=8)
        decision = step(gate, 0, [prefill("req-a", 4)])
        self.assertIn("partial_prefill_not_allowed",
                      kinds(decision))

    def test_prompt_never_fits(self):
        gate = BatchingLedger(policy(
            chunked_prefill=False))
        decision = arrive(gate, "req-a", prompt=32)
        self.assertFalse(decision.allowed)
        self.assertIn("prompt_exceeds_token_budget",
                      kinds(decision))

    def test_prefill_overrun_and_redundant(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a", prompt=8)
        decision = step(gate, 0, [prefill("req-a", 9)])
        self.assertIn("prefill_overrun", kinds(decision))
        self.assertTrue(step(
            gate, 0, [prefill("req-a", 8)]).allowed)
        decision = step(gate, 1, [prefill("req-a", 1)])
        self.assertIn("redundant_prefill",
                      kinds(decision))

    def test_running_request_dropped(self):
        gate = BatchingLedger(policy())
        two_running(gate)
        decision = step(gate, 1, [decode("req-a")])
        self.assertFalse(decision.allowed)
        self.assertIn("running_request_dropped",
                      kinds(decision))

    def test_gap_step_skips_continuity(self):
        gate = BatchingLedger(policy())
        two_running(gate)
        decision = step(gate, 5, [decode("req-a")])
        self.assertTrue(decision.allowed)

    def test_output_claim_and_limit(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a", max_output_tokens=2)
        step(gate, 0, [prefill("req-a", 4)])
        step(gate, 1, [decode("req-a")])
        decision = step(
            gate, 2, [decode("req-a")],
            finished=[{"request_id": "req-a",
                       "output_tokens": 5}])
        self.assertIn("output_token_mismatch",
                      kinds(decision))
        decision = step(
            gate, 2, [decode("req-a")],
            finished=[{"request_id": "req-a",
                       "output_tokens": 2}])
        self.assertTrue(decision.allowed)
        decision = step(gate, 3, [decode("req-a")])
        self.assertIn("finished_request_scheduled",
                      kinds(decision))

    def test_output_limit_without_finish(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a", max_output_tokens=1)
        step(gate, 0, [prefill("req-a", 4)])
        step(gate, 1, [decode("req-a")])
        decision = step(gate, 2, [decode("req-a")])
        self.assertIn("output_limit_exceeded",
                      kinds(decision))

    def test_finish_not_scheduled(self):
        gate = BatchingLedger(policy())
        two_running(gate)
        arrive(gate, "req-c")
        decision = step(
            gate, 1, [decode("req-a"), decode("req-b")],
            finished=[{"request_id": "req-c",
                       "output_tokens": 1}])
        self.assertIn("finish_not_scheduled",
                      kinds(decision))


class PreemptionTests(unittest.TestCase):
    def test_recompute_resume(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a")
        arrive(gate, "req-b")
        step(gate, 0, [prefill("req-a", 4),
                       prefill("req-b", 4)])
        step(gate, 1, [decode("req-a"), decode("req-b")])
        decision = step(
            gate, 2, [decode("req-b")],
            preempted=[{"request_id": "req-a"}])
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.preempted, 1)
        decision = step(gate, 3, [decode("req-a"),
                                  decode("req-b")])
        self.assertIn("decode_before_prefill_complete",
                      kinds(decision))
        self.assertTrue(step(
            gate, 3, [prefill("req-a", 5),
                      decode("req-b")]).allowed)
        decision = step(
            gate, 4, [decode("req-a"), decode("req-b")],
            finished=[{"request_id": "req-a",
                       "output_tokens": 2},
                      {"request_id": "req-b",
                       "output_tokens": 4}])
        self.assertTrue(decision.allowed)

    def test_swap_resume(self):
        gate = BatchingLedger(policy(
            preemption_mode="swap"))
        arrive(gate, "req-a")
        arrive(gate, "req-b")
        step(gate, 0, [prefill("req-a", 4),
                       prefill("req-b", 4)])
        step(gate, 1, [decode("req-a"), decode("req-b")],
             preempted=[])
        step(gate, 2, [decode("req-b")],
             preempted=[{"request_id": "req-a"}])
        decision = step(gate, 3, [decode("req-a"),
                                  decode("req-b")])
        self.assertTrue(decision.allowed)

    def test_preemption_bound(self):
        gate = BatchingLedger(policy(
            max_preemptions_per_request=0))
        two_running(gate)
        decision = step(
            gate, 1, [decode("req-a")],
            preempted=[{"request_id": "req-b"}])
        self.assertIn("preemption_bound_exceeded",
                      kinds(decision))

    def test_invalid_preemption(self):
        gate = BatchingLedger(policy())
        two_running(gate)
        arrive(gate, "req-c")
        decision = step(
            gate, 1, [decode("req-a"), decode("req-b")],
            preempted=[{"request_id": "req-c"}])
        self.assertIn("invalid_preemption",
                      kinds(decision))

    def test_new_admission_before_resume(self):
        gate = BatchingLedger(policy())
        two_running(gate)
        step(gate, 1, [decode("req-a")],
             preempted=[{"request_id": "req-b"}])
        arrive(gate, "req-c", at=2)
        decision = step(gate, 2, [decode("req-a"),
                                  prefill("req-c", 4)])
        self.assertIn(
            "new_admission_before_preempted_resume",
            kinds(decision))

    def test_preempted_starvation(self):
        gate = BatchingLedger(policy(max_wait_steps=1))
        arrive(gate, "req-a")
        arrive(gate, "req-b")
        step(gate, 0, [prefill("req-a", 4),
                       prefill("req-b", 4)])
        step(gate, 1, [decode("req-b")],
             preempted=[{"request_id": "req-a"}])
        self.assertTrue(step(
            gate, 2, [decode("req-b")]).allowed)
        decision = step(gate, 3, [decode("req-b")])
        self.assertIn("starvation_bound_exceeded",
                      kinds(decision))


class LedgerTests(unittest.TestCase):
    def test_unknown_and_duplicate_arrival(self):
        gate = BatchingLedger(policy())
        decision = step(gate, 0, [prefill("req-ghost", 4)])
        self.assertIn("unknown_request", kinds(decision))
        arrive(gate, "req-a")
        decision = arrive(gate, "req-a")
        self.assertIn("duplicate_arrival",
                      kinds(decision))

    def test_abort_paths(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a")
        arrive(gate, "req-b")
        decision = gate.verify_abort(
            "req-a", 0, model_version="model-v3")
        self.assertTrue(decision.allowed)
        self.assertTrue(step(
            gate, 1, [prefill("req-b", 4)]).allowed)
        decision = step(gate, 2, [prefill("req-a", 4),
                                  decode("req-b")])
        self.assertIn("aborted_request_scheduled",
                      kinds(decision))
        decision = gate.verify_abort(
            "req-a", 3, model_version="model-v3")
        self.assertIn("request_not_active",
                      kinds(decision))

    def test_model_version_pin(self):
        gate = BatchingLedger(policy())
        decision = arrive(gate, "req-a",
                          model_version="model-v4")
        self.assertIn("model_version_mismatch",
                      kinds(decision))

    def test_clock_and_duplicate_step(self):
        gate = BatchingLedger(policy())
        two_running(gate)
        decision = step(gate, 0, [decode("req-a"),
                                  decode("req-b")])
        self.assertIn("duplicate_step", kinds(decision))
        gate2 = BatchingLedger(policy())
        arrive(gate2, "req-a", at=5)
        decision = step(gate2, 4, [prefill("req-a", 4)])
        self.assertIn("step_regression", kinds(decision))

    def test_audit_does_not_mutate(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a")
        arrive(gate, "req-b")
        decision = gate.audit_step(
            0, [prefill("req-a", 4), prefill("req-b", 4)],
            model_version="model-v3")
        self.assertTrue(decision.allowed)
        self.assertEqual(gate.accepted, 2)
        decision = step(gate, 0, [prefill("req-a", 4),
                                  prefill("req-b", 4)])
        self.assertTrue(decision.allowed)

    def test_refusal_mutates_nothing(self):
        gate = BatchingLedger(policy())
        arrive(gate, "req-a")
        arrive(gate, "req-b")
        decision = step(gate, 0, [prefill("req-b", 4)])
        self.assertFalse(decision.allowed)
        decision = step(gate, 0, [prefill("req-a", 4),
                                  prefill("req-b", 4)])
        self.assertTrue(decision.allowed)

    def test_invalid_arrival_values(self):
        gate = BatchingLedger(policy())
        decision = arrive(gate, "req-a", prompt=0)
        self.assertIn("invalid_prompt_tokens",
                      kinds(decision))
        decision = arrive(gate, "req-a",
                          max_output_tokens=0)
        self.assertIn("invalid_max_output_tokens",
                      kinds(decision))


class TraceTests(unittest.TestCase):
    def test_check_batching_records(self):
        records = [
            {"tool": "batch_arrival",
             "args": {"request_id": "req-a", "at": 0,
                      "prompt_tokens": 4,
                      "model_version": "model-v3"}},
            {"tool": "batch_step",
             "args": {"at": 0,
                      "scheduled": [prefill("req-a", 4)],
                      "model_version": "model-v3"}},
            {"tool": "publish", "args": {}},
        ]
        report = check_batching(records, policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.requests_admitted, 1)
        self.assertIn("verdict: ok", report.summary())

    def test_check_batching_nested_args(self):
        records = [
            {"tool": "serve",
             "args": {"action": "arrive",
                      "batching": {
                          "request_id": "req-a",
                          "at": 0, "prompt_tokens": 4}}},
            {"tool": "serve",
             "args": {"action": "step",
                      "batching": {
                          "at": 0,
                          "scheduled": [
                              prefill("req-a", 4)]}}},
        ]
        report = check_batching(
            records, BatchingPolicy(max_running=2,
                                    max_batched_tokens=16))
        self.assertTrue(report.ok)

    def test_invalid_record_named(self):
        records = [{"tool": "batch_step",
                    "args": {"at": 0,
                             "scheduled": "req-a"}}]
        report = check_batching(records, policy())
        self.assertFalse(report.ok)
        self.assertIn("invalid_batching_record",
                      report.kinds())

    def test_contract_predicate(self):
        contract = batching_contract(policy())
        records = [
            {"tool": "batch_arrival",
             "args": {"request_id": "req-a", "at": 0,
                      "prompt_tokens": 4,
                      "model_version": "model-v3"}},
            {"tool": "batch_arrival",
             "args": {"request_id": "req-b", "at": 0,
                      "prompt_tokens": 4,
                      "model_version": "model-v3"}},
            {"tool": "batch_step",
             "args": {"at": 0,
                      "scheduled": [prefill("req-b", 4)],
                      "model_version": "model-v3"}},
        ]
        result = contract.predicate(records)
        self.assertIsInstance(result, str)
        self.assertIn("continuous batching broken",
                      result)

    def test_seeded_cases(self):
        result = evaluate_batching()
        self.assertEqual(result["caught"], 27)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 10)
        for entry in seeded_batching_cases():
            report = check_batching(entry["records"],
                                    entry["policy"])
            if entry["planted"]:
                self.assertIn(entry["kind"],
                              report.kinds(),
                              entry["name"])
            else:
                self.assertTrue(report.ok, entry["name"])


if __name__ == "__main__":
    unittest.main()
