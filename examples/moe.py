"""Mixture-of-experts routing contract example.

Eight tokens each select two of four experts at capacity
factor 1.25, so one expert buffer holds five accepted
assignments. A balanced batch seals with exact accounting.
A second batch tries to accept a sixth token at one expert
and is refused: the overflow must be recorded as dropped,
and a seal that undercounts the drop is refused by name.
The same input routed again under the same router must land
on the same experts. The seeded cases then grade the
planted breaks.
"""

from agent_loop_contracts import (
    MoeLedger,
    MoePolicy,
    evaluate_moe,
)


def fill(router, batch_id, start, pairs, fingerprint=None):
    router.begin_batch(
        batch_id, start, len(pairs),
        input_fingerprint=fingerprint)
    step = start + 1
    for offset, experts in enumerate(pairs):
        for expert, dropped in experts:
            router.route(
                batch_id, "t%d" % offset, expert, step,
                dropped=dropped)
            step += 1
    return step


def main():
    policy = MoePolicy(
        num_experts=4, top_k=2, capacity_factor=1.25,
        max_expert_share=0.6, min_expert_share=0.1,
        max_load_imbalance=2.5, max_dropped_share=0.125)
    router = MoeLedger(policy)
    balanced = [((0, False), (1, False)),
                ((2, False), (3, False))] * 4

    step = fill(router, "balanced", 0, balanced,
                fingerprint="input-1")
    sealed = router.seal_batch(
        "balanced", step, claimed_dropped=0,
        claimed_accepted=16, claimed_fully_dropped=0)
    print("balanced batch sealed: allowed=%s accepted=%d "
          "dropped=%d" % (sealed.allowed, sealed.accepted,
                          sealed.dropped))

    overflow = [
        ((0, True), (1, False)), ((0, False), (2, False)),
        ((0, False), (3, False)), ((0, False), (1, False)),
        ((0, False), (2, False)), ((0, False), (3, False)),
        ((1, False), (2, False)), ((1, False), (3, False)),
    ]
    step = fill(router, "overflow", 20, overflow)
    decision = router.seal_batch(
        "overflow", step, claimed_dropped=0)
    print("seal undercounting the drop: allowed=%s [%s]"
          % (decision.allowed, decision.kind))
    decision = router.seal_batch(
        "overflow", step + 1, claimed_dropped=1,
        claimed_accepted=15)
    print("seal with honest accounting: allowed=%s [%s] "
          "dropped=%d" % (decision.allowed, decision.kind,
                          decision.dropped))

    step = fill(router, "replay", 40, balanced,
                fingerprint="input-1")
    decision = router.seal_batch("replay", step)
    print("same input, same routing: allowed=%s [%s]"
          % (decision.allowed, decision.kind))
    print("seeded:", evaluate_moe())


if __name__ == "__main__":
    main()
