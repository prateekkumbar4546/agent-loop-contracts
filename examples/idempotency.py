"""Seeded exactly-once example: duplicate effects and safe retries.

Three runs of the same charge step. Without a key-aware server the
second charge is a duplicate and rolls back. Declaring the tool
key-aware makes the same retry safe, because the server dedupes by
key. Two charges with different keys are two intended effects.

Then the seeded ledger cases: eight planted faults (double charge,
key reuse with a different amount, duplicate email, missing key, and
more) and eight clean runs. Grading records only, nothing re-runs.

Run from the repo root:

    python3 examples/idempotency.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    LoopConfig,
    LoopRunner,
    StepOutcome,
    effect_ledger,
    evaluate_idempotency,
    exactly_once,
    replay_safety,
    seeded_idempotency_cases,
)


def charge_twice(state, i):
    state["charges"] = state.get("charges", 0) + 1
    return StepOutcome(
        state,
        tool="charge",
        args={"amount": 50, "currency": "USD", "idempotency_key": "pay-1"},
        done=i >= 1,
    )


def main():
    print("Same charge twice, server ignores keys:")
    config = LoopConfig(trajectory_contracts=[exactly_once("charge")])
    result = LoopRunner(config).run(charge_twice, {"charges": 0})
    print(result.summary())
    print()

    print("Same retry, server dedupes by key (key_aware=True):")
    config = LoopConfig(
        trajectory_contracts=[exactly_once("charge", key_aware=True)]
    )
    result = LoopRunner(config).run(charge_twice, {"charges": 0})
    print(result.summary())
    print("ledger:", effect_ledger(result, tools=["charge"],
                                     key_aware_tools=["charge"]).summary())
    print("replay:", replay_safety(result, tools=["charge"],
                                     key_aware_tools=["charge"]).summary())
    print()

    report = evaluate_idempotency(seeded_idempotency_cases())
    print(
        "Seeded ledger cases: detected %d of %d faulty, "
        "false positives %d of %d clean."
        % (
            report["detected"],
            report["faulty"],
            report["false_positives"],
            report["clean"],
        )
    )
    for row in report["rows"]:
        print(
            "  %-36s expected %-9s findings %s"
            % (
                row["name"],
                "violation" if row["expect_violation"] else "clean",
                ",".join(row["findings"]) or "none",
            )
        )
    print()
    print("Synthetic seeded records only. They show the checker catches")
    print("the planted classes, not how often real runs duplicate.")


if __name__ == "__main__":
    main()
