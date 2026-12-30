"""Context compaction fidelity contract example.

A constraint, an identifier, an unresolved item, and a
budget value are pinned as they arise, and the budget is
then superseded. A faithful summary is accepted. A summary
that drops the constraint, flips its polarity, or carries
the stale budget is refused by name. The seeded cases then
grade the planted breaks.
"""

from agent_loop_contracts import (
    CompactionLedger,
    CompactionPolicy,
    evaluate_compaction,
)


def build():
    ledger = CompactionLedger(
        CompactionPolicy(max_summary_ratio=0.5))
    ledger.declare_fact(
        "c1", 0, "constraint", "refund-approval",
        "manager approval", polarity="negated", source="user")
    ledger.declare_fact(
        "id1", 1, "identifier", "order", "ORD-1042",
        source="tool:lookup")
    ledger.declare_fact(
        "u1", 2, "unresolved", "address-check",
        "verify postcode", source="user")
    ledger.declare_fact(
        "v1", 3, "value", "budget", "100", source="user")
    ledger.declare_fact(
        "v2", 4, "value", "budget", "150", source="user")
    return ledger


def faithful():
    return [
        {"fact_id": "c1", "value": "manager approval",
         "polarity": "negated", "source": "user"},
        {"fact_id": "id1", "value": "ORD-1042",
         "source": "tool:lookup"},
        {"fact_id": "u1", "value": "verify postcode",
         "source": "user"},
        {"fact_id": "v2", "value": "150", "source": "user",
         "version": 2},
    ]


def main():
    ledger = build()
    dropped = ledger.propose_compaction(
        "cmp-1", 10, 2000, 400, faithful()[1:])
    print("constraint dropped: allowed=%s [%s]"
          % (dropped.allowed, dropped.kind))

    flipped = faithful()
    flipped[0] = dict(flipped[0], polarity="affirmed")
    decision = ledger.propose_compaction(
        "cmp-2", 11, 2000, 400, flipped)
    print("polarity flipped: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    stale = faithful()
    stale[3] = dict(stale[3], value="100", version=1)
    decision = ledger.propose_compaction(
        "cmp-3", 12, 2000, 400, stale)
    print("stale budget carried: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    accepted = ledger.propose_compaction(
        "cmp-4", 13, 2000, 400, faithful(),
        claimed_preserved=4, claimed_dropped=0)
    print("faithful summary: allowed=%s [%s] preserved %d "
          "ratio %g" % (accepted.allowed, accepted.kind,
                        accepted.preserved, accepted.ratio))
    print("seeded:", evaluate_compaction())


if __name__ == "__main__":
    main()
