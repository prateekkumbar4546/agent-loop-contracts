"""Gradient clipping contract example.

Group norms 3 and 4 give a total norm of 5, so a cap
of 1 means one shared coefficient of about 0.2 and
post clip group norms of 0.6 and 0.8. Clipping each
group to the cap on its own lands both at 1.0 under
uneven scale factors and is refused by name, the
shared coefficient is accepted with its arithmetic
recomputed, and the seeded cases then grade the
planted breaks.
"""

from agent_loop_contracts import (
    GradClipLedger,
    GradClipPolicy,
    evaluate_gradclip,
)

GROUPS = {"embed": 3.0, "blocks": 4.0}
CLAIMS = {"claimed_total_norm": 5.0,
          "claimed_coefficient": 0.2,
          "claimed_post_norm": 1.0,
          "claimed_clipped": True}


def main():
    ledger = GradClipLedger(GradClipPolicy())
    decision = ledger.audit_step(
        0, "run", 0, GROUPS,
        claimed_group_post_norms={"embed": 1.0,
                                  "blocks": 1.0},
        **CLAIMS)
    print("per group clipping: allowed=%s [%s] total "
          "%.3f, coefficient %.3f"
          % (decision.allowed, decision.kind,
             decision.total_norm, decision.coefficient))
    decision = ledger.verify_step(
        0, "run", 0, GROUPS,
        claimed_group_post_norms={"embed": 0.6,
                                  "blocks": 0.8},
        **CLAIMS)
    print("global clipping: allowed=%s [%s] total %.3f, "
          "coefficient %.3f, post norm %.3f"
          % (decision.allowed, decision.kind,
             decision.total_norm, decision.coefficient,
             decision.post_norm))
    decision = ledger.verify_finish(
        1, "run", claimed_steps=1,
        claimed_clipped_steps=1, claimed_clip_rate=1.0)
    print("finish: allowed=%s [%s] %d steps, clip "
          "rate %.3f"
          % (decision.allowed, decision.kind,
             decision.steps, decision.clip_rate))

    result = evaluate_gradclip()
    print("seeded cases: caught %d, missed %d, false "
          "positives %d on %d clean"
          % (result["caught"], result["missed"],
             result["false_positives"], result["clean"]))


if __name__ == "__main__":
    main()
