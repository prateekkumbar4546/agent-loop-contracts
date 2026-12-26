"""Seeded fork-join branch contract example.

Two branches fork from a checkpoint at balance 100, with 800 of
1,000 tokens already spent and charge-1 already standing. The left
branch refunds 20 and the right branch refunds 30, each from the
same starting balance. Each branch state is legal; the join is
not, because merging would silently discard one refund, and the
claimed joined total adds the shared base spend once per branch.
Disjoint branches merge clean, with the base counted once. Then
the seeded cases: twelve planted join faults caught, zero false
positives on twelve clean near misses. Synthetic by construction.
They show the rules behave as stated, not how often real joins
conflict.

Run from the repo root:

    python3 examples/fork_join.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    Branch,
    Checkpoint,
    evaluate_fork_join,
    join_branches,
)

CHECKPOINT = Checkpoint.capture(
    run_id="order-7",
    next_step=2,
    state={"balance": 100, "paid": True, "note": "open"},
    tokens_spent=800,
    cost_spent_usd=0.8,
    effect_keys=("charge-1",),
)


def main():
    print("Both branches refund from the same balance:")
    verdict = join_branches(
        CHECKPOINT,
        [
            Branch("left", writes={"balance": 80}, tokens=100,
                   cumulative_tokens=900),
            Branch("right", writes={"balance": 70}, tokens=150,
                   cumulative_tokens=950),
        ],
        max_total_tokens=1000,
        claimed_total_tokens=1850,
    )
    print(verdict.summary())
    print()

    print("Disjoint branches merge, base spend counted once:")
    verdict = join_branches(
        CHECKPOINT,
        [
            Branch("left", writes={"balance": 80}, tokens=100),
            Branch("right", writes={"note": "done"}, tokens=50),
        ],
        max_total_tokens=1000,
    )
    print(verdict.summary())
    print()

    result = evaluate_fork_join()
    print(
        "Seeded cases: %d of %d planted faults caught, "
        "%d false positives on %d clean cases."
        % (
            result["planted_detected"],
            result["planted_total"],
            result["clean_false_positives"],
            result["clean_total"],
        )
    )


if __name__ == "__main__":
    main()
