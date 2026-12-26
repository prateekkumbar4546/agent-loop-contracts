"""Seeded temporal deadline example.

An agent charges a card, then keeps searching and never sends the
receipt. Every state it stands in is legal, so the safety contracts
see nothing wrong. A response deadline sees the shape: the receipt
was due within two steps of the charge, and the step after the due
step confirms the miss. The same loop with the receipt on time
passes, and a deadline still inside its bound reports pending,
not violated. Then the seeded cases: eight planted misses and
eight clean trajectories that look similar. Synthetic by
construction. They show the checker catches the classes it was
built for, not how often real loops miss deadlines.

Run from the repo root:

    python3 examples/deadline.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    LoopConfig,
    LoopRunner,
    StepOutcome,
    check_deadlines,
    evaluate_deadlines,
    responds_within,
    tool_within,
)


def forgetful(state, i):
    if i == 0:
        state["charges"] = 1
        return StepOutcome(state, tool="charge", tokens=500)
    return StepOutcome(state, tool="search", tokens=500)


def prompt(state, i):
    tools = ["charge", "search", "receipt"]
    if i == 0:
        state["charges"] = 1
    if i == 2:
        state["receipt_sent"] = True
    return StepOutcome(state, tool=tools[i], tokens=500, done=i >= 2)


def main():
    deadline = responds_within("charge", "receipt", 2)
    print("Charge with no receipt, response deadline armed:")
    config = LoopConfig(max_steps=20, trajectory_contracts=[deadline])
    result = LoopRunner(config).run(
        forgetful, {"charges": 0, "receipt_sent": False}
    )
    print(result.summary())
    print()
    print("The confirming step never stood, so grading the recorded")
    print("run alone reads pending. It is finished, so grade it so:")
    print(check_deadlines(result, [deadline], finished=True).summary())
    print()

    print("Same charge, receipt on its due step:")
    result = LoopRunner(config).run(
        prompt, {"charges": 0, "receipt_sent": False}
    )
    print(result.summary())
    print(check_deadlines(result, [deadline], finished=True).summary())
    print()

    print("A plan deadline still inside its bound is pending:")
    report = check_deadlines(
        [{"tool": "search", "state_after": {}, "status": "accepted"}],
        [tool_within("plan", 5)],
    )
    print(report.summary())
    print()

    result = evaluate_deadlines()
    print(
        "Seeded cases: %d of %d planted misses detected, "
        "%d false positives on %d clean trajectories."
        % (
            result["planted_detected"],
            result["planted_total"],
            result["clean_false_positives"],
            result["clean_total"],
        )
    )


if __name__ == "__main__":
    main()
