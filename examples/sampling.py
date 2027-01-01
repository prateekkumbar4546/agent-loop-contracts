"""Sampling contract example.

Logits 2, 1, 0, -1 at temperature one give token 0 a
probability of about 0.644, so a declared top-p of 0.64
keeps only token 0. Choosing tail token 1 is refused by
name, choosing token 0 is accepted with its kept set
and probabilities recomputed, and the seeded cases then
grade the planted breaks.
"""

from agent_loop_contracts import (
    SamplingLedger,
    SamplingPolicy,
    evaluate_sampling,
)

LOGITS = {0: 2.0, 1: 1.0, 2: 0.0, 3: -1.0}


def main():
    ledger = SamplingLedger(SamplingPolicy())
    decision = ledger.audit_draw(
        0, "a", 0, LOGITS, 1, top_p=0.64,
        claimed_kept=[0])
    print("tail token: allowed=%s [%s] kept %s"
          % (decision.allowed, decision.kind,
             list(decision.kept)))
    decision = ledger.verify_draw(
        0, "a", 0, LOGITS, 0, top_p=0.64,
        claimed_kept=[0], uniform=0.5)
    print("nucleus token: allowed=%s [%s] kept %s, "
          "kept mass %.3f, chosen probability %.3f"
          % (decision.allowed, decision.kind,
             list(decision.kept), decision.kept_mass,
             decision.chosen_probability))
    decision = ledger.verify_finish(1, "a", claimed_draws=1)
    print("finish: allowed=%s [%s] %d draws"
          % (decision.allowed, decision.kind,
             decision.draws))

    result = evaluate_sampling()
    print("seeded cases: caught %d, missed %d, false "
          "positives %d on %d clean"
          % (result["caught"], result["missed"],
             result["false_positives"], result["clean"]))


if __name__ == "__main__":
    main()
