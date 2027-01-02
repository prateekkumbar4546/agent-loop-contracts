"""Rotary position embedding contract example.

A decode chunk that starts after a five token prefill
sits at absolute position 5, so its first token
rotates by the angles at position 5. Rotating it by
the local index instead leaves the vector unchanged,
which looks harmless and shifts every relative angle
against the cached keys, and is refused by name. The
rotation at the absolute position is accepted with
its arithmetic recomputed, and the seeded cases then
grade the planted breaks.
"""

from agent_loop_contracts import (
    RopeLedger,
    RopePolicy,
    apply_rope,
    evaluate_rope,
)

VECTOR = [1.0, 0.5, -0.25, 2.0, 0.75, -1.5, 0.125, 3.0]


def main():
    ledger = RopeLedger(RopePolicy())
    decision = ledger.audit_token(
        0, "seq", 0, 5, VECTOR, cache_offset=5,
        claimed_rotated=VECTOR)
    print("local index rotation: allowed=%s [%s] "
          "position %d"
          % (decision.allowed, decision.kind,
             decision.position))
    decision = ledger.verify_token(
        0, "seq", 0, 5, VECTOR, cache_offset=5,
        claimed_rotated=apply_rope(VECTOR, 5))
    print("absolute position rotation: allowed=%s [%s] "
          "position %d, next position %d"
          % (decision.allowed, decision.kind,
             decision.position, decision.next_position))
    decision = ledger.verify_finish(
        1, "seq", claimed_tokens=1,
        claimed_last_position=5,
        claimed_next_position=6)
    print("finish: allowed=%s [%s] %d tokens, next "
          "position %d"
          % (decision.allowed, decision.kind,
             decision.tokens, decision.next_position))

    result = evaluate_rope()
    print("seeded cases: caught %d, missed %d, false "
          "positives %d on %d clean"
          % (result["caught"], result["missed"],
             result["false_positives"], result["clean"]))


if __name__ == "__main__":
    main()
