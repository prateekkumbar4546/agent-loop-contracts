"""LoRA adapter contract example.

A rank 8 adapter on q_proj and v_proj is declared
against a pinned base, trained with the base frozen,
and evaluated twice. Merging it and then serving it
again is refused as a double counted delta, serving it
beside the base is accepted, and the seeded cases then
grade the planted breaks.
"""

from agent_loop_contracts import (
    AdapterLedger,
    AdapterPolicy,
    evaluate_adapter,
)

PINS = {"base_model": "base-v3",
        "base_checksum": "sha-base-v3"}


def build():
    return AdapterLedger(AdapterPolicy(
        base_model="base-v3",
        max_trainable_share=0.02,
        base_checksum="sha-base-v3",
        base_params=1000000,
        rank=8,
        alpha=16,
        expected_modules=("q_proj", "v_proj"),
        max_delta_norm=0.25,
        max_total_delta_norm=0.5,
        max_eval_regression=0.01,
        min_passing_evals=2,
        eval_set="eval-v1"))


def modules():
    return [
        {"module": name, "in_features": 512,
         "out_features": 512, "a_norm": 0.3,
         "b_norm": 0.4, "claimed_delta_norm": 0.2}
        for name in ("q_proj", "v_proj")]


def main():
    ledger = build()
    decision = ledger.verify_declare(
        0, "adapter-a", modules(), rank=8, alpha=16,
        claimed_scaling=2.0,
        claimed_trainable_params=16384, **PINS)
    print("declared: allowed=%s [%s] %d trainable, "
          "share %.6f, scaling %.1f"
          % (decision.allowed, decision.kind,
             decision.trainable_params,
             decision.trainable_share, decision.scaling))

    decision = ledger.verify_training(
        1, "adapter-a", steps=100, grad_norm=0.5, **PINS)
    print("trained: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    for at in (2, 3):
        decision = ledger.verify_evaluation(
            at, "adapter-a", score=0.82, base_score=0.80,
            claimed_delta=0.02, eval_set="eval-v1")
    print("evaluated: allowed=%s [%s] %d consecutive "
          "passing"
          % (decision.allowed, decision.kind,
             decision.passing_evals))

    decision = ledger.audit_merge(
        4, "adapter-a", merged_artifact="base-v3-plus-a",
        claimed_merged_params=1000000, **PINS)
    print("merge audit: allowed=%s [%s] %s"
          % (decision.allowed, decision.kind,
             decision.merged_artifact))

    decision = ledger.verify_serve(
        4, ["adapter-a"], **PINS)
    print("served beside base: allowed=%s [%s] "
          "combined rank %d, delta bound %.4f"
          % (decision.allowed, decision.kind,
             decision.combined_rank,
             decision.delta_norm_total))

    merged = build()
    merged.verify_declare(
        0, "adapter-a", modules(), rank=8, alpha=16,
        **PINS)
    merged.verify_training(1, "adapter-a", steps=100,
                           **PINS)
    for at in (2, 3):
        merged.verify_evaluation(
            at, "adapter-a", score=0.82, base_score=0.80,
            eval_set="eval-v1")
    merged.verify_merge(
        4, "adapter-a", merged_artifact="base-v3-plus-a",
        claimed_merged_params=1000000, **PINS)
    decision = merged.verify_serve(5, ["adapter-a"],
                                   **PINS)
    print("merged then served again: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    result = evaluate_adapter()
    print("seeded cases: caught %d, missed %d, false "
          "positives %d on %d clean"
          % (result["caught"], result["missed"],
             result["false_positives"], result["clean"]))


if __name__ == "__main__":
    main()
