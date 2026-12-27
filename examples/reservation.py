"""Budget reservation expiry and reclamation example.

A researcher child reserves 700 of a 1,000 token pool and stalls.
The writer sibling is refused while the reservation is live, the
unspent units are reclaimed at the expiry step, and the sibling
reservation then stands. The stalled child waking up and spending
against its expired reservation is refused by name. The seeded
cases then grade the planted breaks.
"""

from agent_loop_contracts import (
    ReservationLedger,
    evaluate_reservations,
)


def main():
    ledger = ReservationLedger(1000, max_holder_share=0.8)
    decision = ledger.reserve(
        "researcher", 700, 0, ttl_steps=2, reservation_id="r1")
    print("step 0 researcher reserves 700: allowed=%s [%s] "
          "expires at step %d"
          % (decision.allowed, decision.kind,
             decision.expires_step))

    decision = ledger.reserve(
        "writer", 700, 1, ttl_steps=5, reservation_id="r2")
    print("step 1 writer reserves 700: allowed=%s [%s] "
          "available=%d"
          % (decision.allowed, decision.kind, decision.available))

    decision = ledger.reserve(
        "writer", 700, 2, ttl_steps=5, reservation_id="r2")
    print("step 2 writer reserves 700: allowed=%s [%s] "
          "reclaimed=%d available=%d"
          % (decision.allowed, decision.kind, decision.reclaimed,
             decision.available))

    decision = ledger.spend("r1", 100, 3, holder="researcher")
    print("step 3 researcher spends against expired r1: "
          "allowed=%s [%s]" % (decision.allowed, decision.kind))

    decision = ledger.spend("r2", 700, 3, holder="writer")
    print("step 3 writer spends 700: allowed=%s [%s] "
          "committed=%d available=%d"
          % (decision.allowed, decision.kind, decision.committed,
             decision.available))
    print("seeded:", evaluate_reservations())


if __name__ == "__main__":
    main()
