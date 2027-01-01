import json
import math
import os
import tempfile
import unittest

from agent_loop_contracts import (
    AdapterLedger,
    AdapterPolicy,
    adapter_contract,
    adapter_scaling,
    check_adapter,
    evaluate_adapter,
    seeded_adapter_cases,
)
from agent_loop_contracts.cli import main as cli_main


def policy(**overrides):
    kwargs = {
        "base_model": "base-v3",
        "max_trainable_share": 0.02,
        "base_checksum": "sha-base-v3",
        "base_params": 1000000,
        "rank": 8,
        "alpha": 16,
        "expected_modules": ("q_proj", "v_proj"),
        "max_delta_norm": 0.25,
        "max_total_delta_norm": 0.5,
        "max_grad_norm": 1.0,
        "max_eval_regression": 0.01,
        "min_passing_evals": 2,
        "eval_set": "eval-v1",
        "max_stacked_adapters": 2,
        "max_combined_rank": 16,
        "max_serving_weight": 1.0,
    }
    kwargs.update(overrides)
    return AdapterPolicy(**kwargs)


PINS = {"base_model": "base-v3",
        "base_checksum": "sha-base-v3"}


def modules(**overrides):
    rows = [
        {"module": "q_proj", "in_features": 512,
         "out_features": 512, "a_norm": 0.3,
         "b_norm": 0.4, "claimed_delta_norm": 0.2},
        {"module": "v_proj", "in_features": 512,
         "out_features": 512, "a_norm": 0.3,
         "b_norm": 0.4, "claimed_delta_norm": 0.2},
    ]
    for row in rows:
        row.update(overrides.get(row["module"], {}))
    return rows


def declared_gate(**overrides):
    gate = AdapterLedger(policy(**overrides))
    decision = gate.verify_declare(
        0, "adapter-a", modules(), rank=8, alpha=16,
        claimed_scaling=2.0,
        claimed_trainable_params=16384, **PINS)
    assert decision.allowed, decision.message
    return gate


def ready_gate(**overrides):
    gate = declared_gate(**overrides)
    assert gate.verify_training(
        1, "adapter-a", steps=100, grad_norm=0.5,
        **PINS).allowed
    for at in (2, 3):
        assert gate.verify_evaluation(
            at, "adapter-a", score=0.82, base_score=0.80,
            eval_set="eval-v1").allowed
    return gate


def kinds(decision):
    return [f.kind for f in decision.findings]


class PolicyTests(unittest.TestCase):
    def test_policy_round_trip(self):
        pol = policy()
        self.assertEqual(
            AdapterPolicy.from_dict(pol.to_dict()), pol)

    def test_policy_fingerprint_mismatch(self):
        data = policy().to_dict()
        data["rank"] = 4
        with self.assertRaises(ValueError):
            AdapterPolicy.from_dict(data)

    def test_policy_unknown_field(self):
        data = policy().to_dict()
        data["target"] = "all-linear"
        with self.assertRaises(ValueError):
            AdapterPolicy.from_dict(data)

    def test_policy_needs_base_and_share(self):
        with self.assertRaises(ValueError):
            AdapterPolicy.from_dict(
                {"max_trainable_share": 0.02})
        with self.assertRaises(ValueError):
            AdapterPolicy(base_model="base-v3",
                          max_trainable_share=0)

    def test_policy_rejects_bad_scaling_mode(self):
        with self.assertRaises(ValueError):
            policy(scaling_mode="alpha_over_rank_squared")

    def test_scaling_modes(self):
        self.assertEqual(adapter_scaling(16, 8), 2.0)
        self.assertAlmostEqual(
            adapter_scaling(16, 8, "alpha_over_sqrt_rank"),
            16 / math.sqrt(8))
        self.assertEqual(adapter_scaling(16, 8, "alpha"),
                         16.0)


class DeclareTests(unittest.TestCase):
    def test_declare_recomputes_arithmetic(self):
        gate = AdapterLedger(policy())
        decision = gate.verify_declare(
            0, "adapter-a", modules(), rank=8, alpha=16,
            **PINS)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.trainable_params, 16384)
        self.assertAlmostEqual(
            decision.trainable_share,
            16384 / 1016384)
        self.assertEqual(decision.scaling, 2.0)
        self.assertAlmostEqual(decision.delta_norm_total,
                               math.sqrt(0.08))

    def test_wrong_base_refused(self):
        gate = AdapterLedger(policy())
        decision = gate.verify_declare(
            0, "adapter-a", modules(), rank=8, alpha=16,
            base_model="base-v4",
            base_checksum="sha-base-v3")
        self.assertFalse(decision.allowed)
        self.assertIn("base_model_mismatch", kinds(decision))

    def test_alpha_change_refused(self):
        gate = AdapterLedger(policy())
        decision = gate.verify_declare(
            0, "adapter-a", modules(), rank=8, alpha=32,
            **PINS)
        self.assertIn("alpha_mismatch", kinds(decision))

    def test_claimed_scaling_mismatch(self):
        gate = AdapterLedger(policy())
        decision = gate.verify_declare(
            0, "adapter-a", modules(), rank=8, alpha=16,
            claimed_scaling=1.0, **PINS)
        self.assertIn("claimed_scaling_mismatch",
                      kinds(decision))

    def test_impossible_delta_norm_refused(self):
        gate = AdapterLedger(policy(max_delta_norm=0.5,
                                   max_total_delta_norm=1.0))
        decision = gate.verify_declare(
            0, "adapter-a",
            modules(q_proj={"claimed_delta_norm": 0.3}),
            rank=8, alpha=16, **PINS)
        self.assertIn("delta_norm_exceeds_factor_bound",
                      kinds(decision))

    def test_delta_norm_at_factor_bound_passes(self):
        gate = AdapterLedger(policy(max_delta_norm=0.25))
        decision = gate.verify_declare(
            0, "adapter-a",
            modules(q_proj={"claimed_delta_norm": 0.24}),
            rank=8, alpha=16, **PINS)
        self.assertTrue(decision.allowed, decision.message)

    def test_missing_module_refused(self):
        gate = AdapterLedger(policy())
        decision = gate.verify_declare(
            0, "adapter-a", modules()[:1], rank=8,
            alpha=16, **PINS)
        self.assertIn("missing_module", kinds(decision))

    def test_duplicate_declaration_refused(self):
        gate = declared_gate()
        decision = gate.verify_declare(
            1, "adapter-a", modules(), rank=8, alpha=16,
            **PINS)
        self.assertIn("duplicate_adapter", kinds(decision))

    def test_share_cap_refused(self):
        gate = AdapterLedger(
            policy(max_trainable_share=0.01))
        decision = gate.verify_declare(
            0, "adapter-a", modules(), rank=8, alpha=16,
            **PINS)
        self.assertIn("trainable_share_exceeded",
                      kinds(decision))

    def test_missing_base_params_refused(self):
        gate = AdapterLedger(AdapterPolicy(
            base_model="base-v3",
            max_trainable_share=0.02))
        decision = gate.verify_declare(
            0, "adapter-a", modules(), rank=8, alpha=16,
            base_model="base-v3")
        self.assertIn("missing_base_params",
                      kinds(decision))

    def test_audit_does_not_mutate(self):
        gate = AdapterLedger(policy())
        decision = gate.audit_declare(
            0, "adapter-a", modules(), rank=8, alpha=16,
            **PINS)
        self.assertTrue(decision.allowed)
        self.assertEqual(gate.checked, 0)
        again = gate.verify_declare(
            0, "adapter-a", modules(), rank=8, alpha=16,
            **PINS)
        self.assertTrue(again.allowed)


class TrainingEvalTests(unittest.TestCase):
    def test_base_moving_during_training_refused(self):
        gate = declared_gate()
        decision = gate.verify_training(
            1, "adapter-a", steps=10,
            base_model="base-v3",
            base_checksum="sha-moved")
        self.assertIn("base_checksum_mismatch",
                      kinds(decision))

    def test_training_resets_eval_evidence(self):
        gate = ready_gate()
        self.assertTrue(gate.verify_training(
            4, "adapter-a", steps=10, grad_norm=0.5,
            **PINS).allowed)
        decision = gate.verify_serve(
            5, ["adapter-a"], **PINS)
        self.assertIn("insufficient_passing_evals",
                      kinds(decision))

    def test_eval_regression_blocks_then_clears(self):
        gate = declared_gate()
        gate.verify_training(1, "adapter-a", steps=100,
                             **PINS)
        gate.verify_evaluation(
            2, "adapter-a", score=0.82, base_score=0.80,
            eval_set="eval-v1")
        bad = gate.verify_evaluation(
            3, "adapter-a", score=0.75, base_score=0.80,
            eval_set="eval-v1")
        self.assertFalse(bad.allowed)
        self.assertTrue(bad.eval_blocked)
        blocked = gate.verify_serve(4, ["adapter-a"],
                                    **PINS)
        self.assertIn("eval_blocked_serve",
                      kinds(blocked))
        for at in (5, 6):
            gate.verify_evaluation(
                at, "adapter-a", score=0.82,
                base_score=0.80, eval_set="eval-v1")
        served = gate.verify_serve(7, ["adapter-a"],
                                   **PINS)
        self.assertTrue(served.allowed, served.message)

    def test_audit_eval_does_not_block(self):
        gate = ready_gate()
        decision = gate.audit_evaluation(
            4, "adapter-a", score=0.5, base_score=0.80,
            eval_set="eval-v1")
        self.assertFalse(decision.allowed)
        served = gate.verify_serve(4, ["adapter-a"],
                                   **PINS)
        self.assertTrue(served.allowed, served.message)

    def test_claimed_eval_delta_mismatch(self):
        gate = declared_gate()
        decision = gate.verify_evaluation(
            1, "adapter-a", score=0.82, base_score=0.80,
            claimed_delta=0.10, eval_set="eval-v1")
        self.assertIn("claimed_eval_delta_mismatch",
                      kinds(decision))

    def test_step_regression_refused(self):
        gate = declared_gate()
        decision = gate.verify_training(
            0, "adapter-a", steps=10, grad_norm=0.5,
            **PINS)
        # Same step is allowed; an earlier one is not.
        self.assertTrue(decision.allowed)
        gate.verify_training(5, "adapter-a", steps=10,
                             grad_norm=0.5, **PINS)
        decision = gate.verify_training(
            4, "adapter-a", steps=10, grad_norm=0.5,
            **PINS)
        self.assertIn("step_regression", kinds(decision))


class MergeServeTests(unittest.TestCase):
    def test_merge_then_serve_refused(self):
        gate = ready_gate()
        merged = gate.verify_merge(
            4, "adapter-a",
            merged_artifact="base-v3-plus-a",
            claimed_merged_params=1000000, **PINS)
        self.assertTrue(merged.allowed, merged.message)
        decision = gate.verify_serve(5, ["adapter-a"],
                                     **PINS)
        self.assertIn("merged_adapter_served_again",
                      kinds(decision))

    def test_double_merge_refused(self):
        gate = ready_gate()
        gate.verify_merge(
            4, "adapter-a",
            merged_artifact="base-v3-plus-a", **PINS)
        decision = gate.verify_merge(
            5, "adapter-a",
            merged_artifact="base-v3-plus-a2", **PINS)
        self.assertIn("duplicate_merge", kinds(decision))

    def test_serve_stack_combined_rank(self):
        gate = ready_gate(max_total_delta_norm=2.0)
        gate.verify_declare(4, "adapter-b", modules(),
                            rank=8, alpha=16, **PINS)
        gate.verify_training(5, "adapter-b", steps=100,
                             **PINS)
        for at in (6, 7):
            gate.verify_evaluation(
                at, "adapter-b", score=0.82,
                base_score=0.80, eval_set="eval-v1")
        decision = gate.verify_serve(
            8, ["adapter-a", "adapter-b"],
            weights=[0.5, 0.5], claimed_combined_rank=16,
            **PINS)
        self.assertTrue(decision.allowed, decision.message)
        self.assertEqual(decision.combined_rank, 16)
        self.assertAlmostEqual(decision.delta_norm_total,
                               math.sqrt(0.08))

    def test_combined_norm_above_triangle_refused(self):
        gate = ready_gate()
        decision = gate.verify_serve(
            4, ["adapter-a"], claimed_total_delta_norm=0.9,
            **PINS)
        self.assertIn(
            "combined_delta_norm_exceeds_triangle_bound",
            kinds(decision))

    def test_unknown_adapter_refused(self):
        gate = AdapterLedger(policy())
        decision = gate.verify_serve(0, ["ghost"], **PINS)
        self.assertIn("unknown_adapter", kinds(decision))


class TraceTests(unittest.TestCase):
    def test_check_adapter_records(self):
        records = [
            {"tool": "adapter_declare",
             "args": dict(PINS, at=0,
                          adapter_id="adapter-a",
                          modules=modules(), rank=8,
                          alpha=16)},
            {"tool": "adapter_evaluation",
             "args": {"at": 1, "adapter_id": "adapter-a",
                      "score": 0.82, "base_score": 0.80,
                      "eval_set": "eval-v1"}},
            {"tool": "adapter_evaluation",
             "args": {"at": 2, "adapter_id": "adapter-a",
                      "score": 0.82, "base_score": 0.80,
                      "eval_set": "eval-v1"}},
            {"tool": "adapter_serve",
             "args": dict(PINS, at=3,
                          adapter_ids=["adapter-a"])},
        ]
        report = check_adapter(records, policy())
        self.assertTrue(report.ok, report.summary())
        self.assertEqual(report.serves, 1)

    def test_action_records_nested(self):
        records = [
            {"tool": "step",
             "args": {"adapter": dict(
                 PINS, action="declare", at=0,
                 adapter_id="adapter-a",
                 modules=modules(), rank=8, alpha=16)}},
        ]
        report = check_adapter(records, policy())
        self.assertTrue(report.ok, report.summary())

    def test_contract_predicate(self):
        contract = adapter_contract(policy())
        records = [
            {"tool": "adapter_serve",
             "args": dict(PINS, at=0,
                          adapter_ids=["ghost"])}]
        violation = contract.check(records)
        self.assertIsNotNone(violation)
        self.assertIn("unknown_adapter", violation.message)

    def test_seeded_cases(self):
        result = evaluate_adapter()
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertGreaterEqual(result["caught"], 25)
        for entry in seeded_adapter_cases():
            report = check_adapter(entry["records"],
                                   entry["policy"])
            if entry["planted"]:
                self.assertIn(entry["kind"],
                              report.kinds(), entry["name"])
            else:
                self.assertTrue(report.ok, entry["name"])

    def test_cli_adapter(self):
        records = [
            {"tool": "adapter_declare",
             "args": dict(PINS, at=0,
                          adapter_id="adapter-a",
                          modules=modules(), rank=8,
                          alpha=16)},
            {"tool": "adapter_serve",
             "args": dict(PINS, at=1,
                          adapter_ids=["adapter-a"])},
        ]
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False) as fh:
            json.dump(records, fh)
            path = fh.name
        try:
            code = cli_main([
                "adapter", path,
                "--base-model", "base-v3",
                "--max-trainable-share", "0.02",
                "--base-checksum", "sha-base-v3",
                "--base-params", "1000000",
                "--json"])
        finally:
            os.unlink(path)
        # Serve before any evaluation is refused.
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
