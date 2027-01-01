"""Quantization calibration drift contract example.

An int8 artifact is calibrated on two layers with a one
percent saturation cap and a two window promotion gate.
A window where live activations saturate four percent
of one layer is refused by name and blocks promotion,
two faithful windows clear the block, and the artifact
promotes. The seeded cases then grade the planted
breaks.
"""

from agent_loop_contracts import (
    QuantizationLedger,
    QuantizationPolicy,
    evaluate_quantization,
)


def build():
    return QuantizationLedger(QuantizationPolicy(
        bits=8,
        max_saturation_share=0.01,
        group_size=128,
        min_calibration_samples=512,
        max_scale_drift=0.02,
        max_range_expansion=0.05,
        max_relative_error=0.02,
        min_cosine_similarity=0.99,
        max_perplexity_delta=0.1,
        min_passing_windows=2,
        expected_layers=("layer-a", "layer-b"),
        model_version="model-v3",
        calibration_set="calib-v1",
        quantizer_version="quant-v2"))


def calibration():
    return [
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


def window(saturated_a=5):
    return [
        {"layer": "layer-a", "observed_min": -1.2,
         "observed_max": 1.2, "saturated": saturated_a,
         "total": 1000, "scale": 0.0101,
         "zero_point": 128, "mean_abs_error": 0.001,
         "reference_rms": 0.1,
         "cosine_similarity": 0.995},
        {"layer": "layer-b", "observed_min": -1.9,
         "observed_max": 3.0, "saturated": 8,
         "total": 1000, "scale": 0.02,
         "zero_point": 100, "mean_abs_error": 0.002,
         "reference_rms": 0.2,
         "cosine_similarity": 0.994},
    ]


PINS = {"model_version": "model-v3",
        "calibration_set": "calib-v1",
        "quantizer_version": "quant-v2"}


def main():
    ledger = build()
    decision = ledger.verify_calibration(
        0, calibration(), **PINS)
    print("calibrated: allowed=%s [%s] epoch %d"
          % (decision.allowed, decision.kind,
             decision.epoch))

    decision = ledger.verify_window(
        1, window(saturated_a=40),
        reference_perplexity=10.0,
        quantized_perplexity=10.05, **PINS)
    print("saturation drift: allowed=%s [%s] worst %s "
          "at %.3f"
          % (decision.allowed, decision.kind,
             decision.worst_layer,
             decision.max_saturation_share))

    decision = ledger.verify_promotion(
        2, "model-v3-int8", model_version="model-v3")
    print("promote after breach: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    for at in (3, 4):
        decision = ledger.verify_window(
            at, window(), reference_perplexity=10.0,
            quantized_perplexity=10.05, **PINS)
    print("faithful windows: allowed=%s [%s] %d "
          "consecutive passing"
          % (decision.allowed, decision.kind,
             decision.consecutive_passing_windows))

    decision = ledger.verify_promotion(
        5, "model-v3-int8", model_version="model-v3",
        claimed_epoch=1, claimed_passing_windows=2)
    print("promoted: allowed=%s [%s] %s"
          % (decision.allowed, decision.kind,
             decision.promoted_artifact))

    result = evaluate_quantization()
    print("seeded cases: caught %d, missed %d, false "
          "positives %d on %d clean"
          % (result["caught"], result["missed"],
             result["false_positives"], result["clean"]))


if __name__ == "__main__":
    main()
