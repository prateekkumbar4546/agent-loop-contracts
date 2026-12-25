"""Seeded contract gap fuzzing example.

The contract set only guards the balance. The oracle names the bad
state nobody wrote a rule for: shipped but not paid. The fuzzer
mutates a clean seed state, finds the gap, and shrinks it to a small
reproducer. Adding the missing invariant closes the gap, and the
same run then reports every forbidden candidate blocked.

Then the seeded cases: seven planted gaps and six clean contract
sets. Synthetic by construction. They show the fuzzer catches the
classes it was built for, not how often real contract sets have gaps.

Run from the repo root:

    python3 examples/fuzz.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    evaluate_fuzzer,
    fuzz_contracts,
    invariant,
    non_negative,
)

SEED = {"balance": 50, "paid": True, "shipped": True}


def shipped_unpaid(state):
    return bool(state.get("shipped")) and not state.get("paid")


def main():
    print("Balance guarded, ship-before-pay rule missing:")
    report = fuzz_contracts(
        [non_negative("balance")], [SEED], shipped_unpaid,
        iterations=300,
    )
    print(report.summary())
    print()

    print("Same oracle, missing invariant added:")
    guard = invariant(
        "paid_before_ship",
        lambda s: not s.get("shipped") or bool(s.get("paid"))
        or "shipped before payment",
    )
    report = fuzz_contracts(
        [non_negative("balance"), guard], [SEED], shipped_unpaid,
        iterations=300,
    )
    print(report.summary())
    print()

    result = evaluate_fuzzer()
    print(
        "Seeded cases: %d of %d planted gaps detected, "
        "%d false positives on %d clean contract sets."
        % (
            result["planted_detected"],
            result["planted_total"],
            result["clean_false_positives"],
            result["clean_total"],
        )
    )


if __name__ == "__main__":
    main()
