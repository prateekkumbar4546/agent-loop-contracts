import json
import os
import tempfile
import unittest

from agent_loop_contracts import (
    QuantizationLedger,
    QuantizationPolicy,
    check_quantization,
    evaluate_quantization,
    quantization_contract,
    seeded_quantization_cases,
)
from agent_loop_contracts.cli import main as cli_main


def policy(**overrides):
    kwargs = {
        "bits": 8,
        "max_saturation_share": 0.01,
        "group_size": 128,
        "min_calibration_samples": 512,
        "max_scale_drift": 0.02,
        "max_range_expansion": 0.05,
        "max_relative_error": 0.02,
        "min_cosine_similarity": 0.99,
        "max_output_mean_shift": 0.05,
        "max_perplexity_delta": 0.1,
        "max_windows_since_calibration": 4,
        "min_passing_windows": 2,
        "expected_layers": ("layer-a", "layer-b"),
        "model_version": "model-v3",
        "calibration_set": "calib-v1",
        "quantizer_version": "quant-v2",
    }
    kwargs.update(overrides)
    return QuantizationPolicy(**kwargs)


PINS = {"model_version": "model-v3",
        "calibration_set": "calib-v1",
        "quantizer_version": "quant-v2"}


def calibration(**overrides):
    layers = [
        {"layer": "layer-a", "scale": 0.01,
         "zero_point": 128, "clip_min": -1.28,
         "clip_max": 1.27, "samples": 1024,
         "group_size": 128, "saturated": 5,
         "total": 1000},
        {"layer": "layer-b", "scale": 0.02,
         "zero_point": 100, "clip_min": -2.0,
         "clip_max": 3.1, "samples": 1024,
         "group_size": 128, "saturated": 8,
         "total": 1000},
    ]
    for layer in layers:
        layer.update(overrides.get(layer["layer"], {}))
    return layers


def window(**overrides):
    layers = [
        {"layer": "layer-a", "observed_min": -1.2,
         "observed_max": 1.2, "saturated": 5,
         "total": 1000, "scale": 0.0101,
         "zero_point": 128, "mean_abs_error": 0.001,
         "reference_rms": 0.1,
         "claimed_relative_error": 0.01,
         "cosine_similarity": 0.995,
         "reference_mean": 0.0, "quantized_mean": 0.001,
         "reference_std": 0.1},
        {"layer": "layer-b", "observed_min": -1.9,
         "observed_max": 3.0, "saturated": 8,
         "total": 1000, "scale": 0.02,
         "zero_point": 100, "mean_abs_error": 0.002,
         "reference_rms": 0.2,
         "claimed_relative_error": 0.01,
         "cosine_similarity": 0.994,
         "reference_mean": 0.1,
         "quantized_mean": 0.102,
         "reference_std": 0.2},
    ]
    for layer in layers:
        layer.update(overrides.get(layer["layer"], {}))
    return layers


def calibrated_gate(**overrides):
    gate = QuantizationLedger(policy(**overrides))
    decision = gate.verify_calibration(
        0, calibration(), **PINS)
    assert decision.allowed, decision.message
    return gate


def kinds(decision):
    return [f.kind for f in decision.findings]


class PolicyTests(unittest.TestCase):
    def test_policy_round_trip(self):
        pol = policy(symmetric=True)
        again = QuantizationPolicy.from_dict(pol.to_dict())
        self.assertEqual(again, pol)

    def test_policy_fingerprint_mismatch(self):
        data = policy().to_dict()
        data["bits"] = 4
        with self.assertRaises(ValueError):
            QuantizationPolicy.from_dict(data)

    def test_policy_unknown_field(self):
        data = policy().to_dict()
        data["scheme"] = "gptq"
        with self.assertRaises(ValueError):
            QuantizationPolicy.from_dict(data)

    def test_policy_needs_scheme_and_cap(self):
        with self.assertRaises(ValueError):
            QuantizationPolicy.from_dict({"bits": 8})
        with self.assertRaises(ValueError):
            QuantizationPolicy(
                bits=1, max_saturation_share=0.01)
        with self.assertRaises(ValueError):
            QuantizationPolicy(
                bits=8, max_saturation_share=1.5)

    def test_policy_rejects_bad_switches(self):
        with self.assertRaises(ValueError):
            policy(min_cosine_similarity=1.5)
        with self.assertRaises(ValueError):
            policy(max_scale_drift=-0.1)
        with self.assertRaises(ValueError):
            policy(min_passing_windows=0)
        with self.assertRaises(ValueError):
            policy(expected_layers=("layer-a", "layer-a"))
        with self.assertRaises(ValueError):
            policy(symmetric="yes")

    def test_max_code(self):
        self.assertEqual(policy().max_code, 255)
        self.assertEqual(policy(bits=4).max_code, 15)


class CalibrationTests(unittest.TestCase):
    def test_faithful_calibration_accepted(self):
        gate = QuantizationLedger(policy())
        decision = gate.verify_calibration(
            0, calibration(), **PINS)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.epoch, 1)
        self.assertEqual(decision.layers, 2)
        self.assertEqual(decision.worst_layer, "layer-b")
        self.assertAlmostEqual(
            decision.max_saturation_share, 0.008)

    def test_silent_rebaseline_refused(self):
        gate = calibrated_gate()
        decision = gate.verify_calibration(
            1, calibration(), **PINS)
        self.assertFalse(decision.allowed)
        self.assertIn("duplicate_calibration",
                      kinds(decision))

    def test_clip_outside_representable(self):
        gate = QuantizationLedger(policy())
        decision = gate.verify_calibration(
            0, calibration(
                **{"layer-a": {"clip_max": 1.5}}), **PINS)
        self.assertIn("clip_outside_representable_range",
                      kinds(decision))

    def test_clip_narrower_than_representable_ok(self):
        gate = QuantizationLedger(policy())
        decision = gate.verify_calibration(
            0, calibration(**{"layer-a": {
                "clip_min": -1.0, "clip_max": 1.0}}),
            **PINS)
        self.assertTrue(decision.allowed)

    def test_asymmetric_under_symmetric(self):
        gate = QuantizationLedger(policy(symmetric=True))
        decision = gate.verify_calibration(
            0, calibration(), **PINS)
        self.assertIn(
            "asymmetric_clip_under_symmetric_scheme",
            kinds(decision))

    def test_thin_calibration_refused(self):
        gate = QuantizationLedger(policy())
        decision = gate.verify_calibration(
            0, calibration(
                **{"layer-a": {"samples": 64}}), **PINS)
        self.assertIn("insufficient_calibration_samples",
                      kinds(decision))

    def test_missing_expected_layer(self):
        gate = QuantizationLedger(policy())
        decision = gate.verify_calibration(
            0, calibration()[:1], **PINS)
        self.assertIn("missing_calibrated_layer",
                      kinds(decision))

    def test_zero_point_outside_codes(self):
        gate = QuantizationLedger(policy())
        decision = gate.verify_calibration(
            0, calibration(
                **{"layer-a": {"zero_point": 300}}),
            **PINS)
        self.assertIn("zero_point_out_of_range",
                      kinds(decision))

    def test_calibration_already_saturating(self):
        gate = QuantizationLedger(policy())
        decision = gate.verify_calibration(
            0, calibration(
                **{"layer-a": {"saturated": 50}}), **PINS)
        self.assertIn("saturation_share_exceeded",
                      kinds(decision))

    def test_version_pins(self):
        gate = QuantizationLedger(policy())
        decision = gate.verify_calibration(
            0, calibration(), model_version="model-v4",
            calibration_set="calib-v2",
            quantizer_version="quant-v9")
        self.assertIn("model_version_mismatch",
                      kinds(decision))
        self.assertIn("calibration_set_mismatch",
                      kinds(decision))
        self.assertIn("quantizer_version_mismatch",
                      kinds(decision))

    def test_refused_calibration_sets_no_baseline(self):
        gate = QuantizationLedger(policy())
        gate.verify_calibration(
            0, calibration(
                **{"layer-a": {"samples": 1}}), **PINS)
        decision = gate.verify_window(1, window(), **PINS)
        self.assertIn("window_before_calibration",
                      kinds(decision))


class WindowTests(unittest.TestCase):
    def test_faithful_window_accepted(self):
        gate = calibrated_gate()
        decision = gate.verify_window(
            1, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05,
            claimed_perplexity_delta=0.05,
            claimed_max_saturation_share=0.008,
            claimed_mean_saturation_share=0.0065, **PINS)
        self.assertTrue(decision.allowed)
        self.assertEqual(
            decision.consecutive_passing_windows, 1)
        self.assertAlmostEqual(
            decision.max_scale_drift, 0.01)

    def test_saturation_past_cap(self):
        gate = calibrated_gate()
        decision = gate.verify_window(
            1, window(**{"layer-a": {"saturated": 40}}),
            reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertFalse(decision.allowed)
        self.assertIn("saturation_share_exceeded",
                      kinds(decision))
        self.assertTrue(decision.drift_blocked)

    def test_scale_drift_past_allowance(self):
        gate = calibrated_gate()
        decision = gate.verify_window(
            1, window(**{"layer-a": {"scale": 0.011}}),
            reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertIn("scale_drift_exceeded",
                      kinds(decision))

    def test_scale_pinned_by_default(self):
        gate = calibrated_gate(max_scale_drift=0.0)
        decision = gate.verify_window(
            1, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertIn("scale_drift_exceeded",
                      kinds(decision))

    def test_zero_point_moved(self):
        gate = calibrated_gate()
        decision = gate.verify_window(
            1, window(**{"layer-b": {"zero_point": 101}}),
            reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertIn("zero_point_changed",
                      kinds(decision))

    def test_missing_and_unknown_layers(self):
        gate = calibrated_gate()
        decision = gate.verify_window(
            1, window()[:1] + [
                {"layer": "layer-c",
                 "observed_min": -1.0,
                 "observed_max": 1.0, "saturated": 0,
                 "total": 1000}],
            reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertIn("missing_layer", kinds(decision))
        self.assertIn("unknown_layer", kinds(decision))

    def test_range_expansion(self):
        gate = calibrated_gate()
        decision = gate.verify_window(
            1, window(
                **{"layer-a": {"observed_max": 1.6}}),
            reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertIn("range_expansion_exceeded",
                      kinds(decision))

    def test_error_metric_bounds(self):
        gate = calibrated_gate()
        decision = gate.verify_window(
            1, window(**{"layer-a": {
                "mean_abs_error": 0.005,
                "claimed_relative_error": 0.05,
                "cosine_similarity": 0.97,
                "quantized_mean": 0.02}}),
            reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertIn("relative_error_exceeded",
                      kinds(decision))
        self.assertIn("cosine_similarity_below_floor",
                      kinds(decision))
        self.assertIn("output_mean_shift_exceeded",
                      kinds(decision))

    def test_missing_metric_refused(self):
        gate = calibrated_gate()
        layers = window()
        del layers[0]["cosine_similarity"]
        decision = gate.verify_window(
            1, layers, reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertIn("missing_cosine_similarity",
                      kinds(decision))

    def test_perplexity_delta(self):
        gate = calibrated_gate()
        decision = gate.verify_window(
            1, window(), reference_perplexity=10.0,
            quantized_perplexity=10.4,
            claimed_perplexity_delta=0.4, **PINS)
        self.assertIn("perplexity_delta_exceeded",
                      kinds(decision))

    def test_claimed_stats_recomputed(self):
        gate = calibrated_gate()
        decision = gate.verify_window(
            1, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05,
            claimed_max_saturation_share=0.001, **PINS)
        self.assertIn(
            "claimed_quantization_stats_mismatch",
            kinds(decision))

    def test_duplicate_window_and_regression(self):
        gate = calibrated_gate()
        gate.verify_window(
            1, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        decision = gate.verify_window(
            1, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertIn("duplicate_window", kinds(decision))
        decision = gate.verify_window(
            0, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertIn("step_regression", kinds(decision))

    def test_stale_window_refused(self):
        gate = calibrated_gate(
            max_windows_since_calibration=1)
        gate.verify_window(
            1, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        decision = gate.verify_window(
            2, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertIn("calibration_stale",
                      kinds(decision))

    def test_audit_window_does_not_block(self):
        gate = calibrated_gate()
        decision = gate.audit_window(
            1, window(**{"layer-a": {"saturated": 40}}),
            reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        self.assertFalse(decision.allowed)
        gate.verify_window(
            1, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        gate.verify_window(
            2, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        decision = gate.verify_promotion(
            3, "model-v3-int8", model_version="model-v3")
        self.assertTrue(decision.allowed)


class PromotionTests(unittest.TestCase):
    def passing_gate(self):
        gate = calibrated_gate()
        for at in (1, 2):
            gate.verify_window(
                at, window(), reference_perplexity=10.0,
                quantized_perplexity=10.05, **PINS)
        return gate

    def test_promotion_after_gate(self):
        gate = self.passing_gate()
        decision = gate.verify_promotion(
            3, "model-v3-int8", model_version="model-v3",
            claimed_epoch=1, claimed_passing_windows=2)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.promoted_artifact,
                         "model-v3-int8")

    def test_promotion_too_early(self):
        gate = calibrated_gate()
        gate.verify_window(
            1, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        decision = gate.verify_promotion(
            2, "model-v3-int8", model_version="model-v3")
        self.assertIn("insufficient_passing_windows",
                      kinds(decision))

    def test_breach_blocks_until_cleared(self):
        gate = self.passing_gate()
        gate.verify_window(
            3, window(**{"layer-a": {"saturated": 40}}),
            reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
        decision = gate.verify_promotion(
            4, "model-v3-int8", model_version="model-v3")
        self.assertIn("promotion_after_drift_breach",
                      kinds(decision))
        for at in (5, 6):
            gate.verify_window(
                at, window(), reference_perplexity=10.0,
                quantized_perplexity=10.05, **PINS)
        decision = gate.verify_promotion(
            7, "model-v3-int8", model_version="model-v3")
        self.assertTrue(decision.allowed)

    def test_duplicate_promotion(self):
        gate = self.passing_gate()
        gate.verify_promotion(
            3, "model-v3-int8", model_version="model-v3")
        decision = gate.verify_promotion(
            4, "model-v3-int8b", model_version="model-v3")
        self.assertIn("duplicate_promotion",
                      kinds(decision))

    def test_epoch_claim_mismatch(self):
        gate = self.passing_gate()
        decision = gate.verify_promotion(
            3, "model-v3-int8", model_version="model-v3",
            claimed_epoch=2)
        self.assertIn("claimed_epoch_mismatch",
                      kinds(decision))

    def test_recalibration_starts_new_epoch(self):
        gate = self.passing_gate()
        decision = gate.verify_recalibration(
            3, calibration(),
            reason="live range outgrew the clip", **PINS)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.epoch, 2)
        self.assertEqual(
            decision.consecutive_passing_windows, 0)
        decision = gate.verify_promotion(
            4, "model-v3-int8", model_version="model-v3")
        self.assertIn("insufficient_passing_windows",
                      kinds(decision))

    def test_recalibration_needs_reason(self):
        gate = calibrated_gate()
        decision = gate.verify_recalibration(
            1, calibration(), **PINS)
        self.assertIn("missing_recalibration_reason",
                      kinds(decision))

    def test_recalibration_can_be_disallowed(self):
        gate = calibrated_gate(allow_recalibration=False)
        decision = gate.verify_recalibration(
            1, calibration(), reason="drift", **PINS)
        self.assertIn("recalibration_not_allowed",
                      kinds(decision))


class RecordGradingTests(unittest.TestCase):
    def records(self):
        return [
            {"tool": "quantization_calibration",
             "args": {"at": 0, "layers": calibration(),
                      **PINS}},
            {"tool": "quantization_window",
             "args": {"at": 1, "layers": window(),
                      "reference_perplexity": 10.0,
                      "quantized_perplexity": 10.05,
                      **PINS}},
            {"tool": "quantization_window",
             "args": {"at": 2, "layers": window(),
                      "reference_perplexity": 10.0,
                      "quantized_perplexity": 10.05,
                      **PINS}},
            {"tool": "quantization_promotion",
             "args": {"at": 3,
                      "artifact_version":
                      "model-v3-int8",
                      "model_version": "model-v3"}},
        ]

    def test_check_records_ok(self):
        report = check_quantization(self.records(),
                                    policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.promotions, 1)
        self.assertEqual(report.windows_passed, 2)
        self.assertIn("epoch: 1", report.summary())

    def test_check_nested_and_action_records(self):
        records = [
            {"tool": "serve",
             "args": {"action": "calibrate", "at": 0,
                      "quantization": {
                          "layers": calibration(),
                          **PINS}}},
            {"tool": "serve",
             "args": {"action": "window", "at": 1,
                      "layers": window(
                          **{"layer-a": {
                              "saturated": 40}}),
                      "reference_perplexity": 10.0,
                      "quantized_perplexity": 10.05,
                      **PINS}},
        ]
        report = check_quantization(records, policy())
        self.assertFalse(report.ok)
        self.assertIn("saturation_share_exceeded",
                      report.kinds())

    def test_contract_names_first_break(self):
        contract = quantization_contract(policy())
        records = self.records()
        records[1]["args"]["layers"] = window(
            **{"layer-a": {"saturated": 40}})
        result = contract.predicate(records)
        self.assertIn("saturation_share_exceeded", result)

    def test_seeded_cases(self):
        result = evaluate_quantization()
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["caught"], 30)
        self.assertEqual(result["clean"], 10)
        for entry in seeded_quantization_cases():
            if entry["planted"]:
                report = check_quantization(
                    entry["records"], entry["policy"])
                self.assertIn(entry["kind"],
                              report.kinds(), entry["name"])

    def test_cli_quantization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trace.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"records": self.records()}, fh)
            code = cli_main([
                "quantization", path, "--bits", "8",
                "--max-saturation-share", "0.01",
                "--group-size", "128",
                "--min-calibration-samples", "512",
                "--max-scale-drift", "0.02",
                "--max-range-expansion", "0.05",
                "--max-relative-error", "0.02",
                "--min-cosine-similarity", "0.99",
                "--max-output-mean-shift", "0.05",
                "--max-perplexity-delta", "0.1",
                "--min-passing-windows", "2",
                "--expected-layers", "layer-a,layer-b",
                "--model-version", "model-v3",
                "--calibration-set", "calib-v1",
                "--quantizer-version", "quant-v2",
                "--json"])
            self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
