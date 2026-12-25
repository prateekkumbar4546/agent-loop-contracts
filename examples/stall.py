"""Seeded stall and cycle detection example.

An agent alternates search and summarise forever. Every state is
legal and no tool runs twice in a row, so the usual contracts see
nothing wrong and only the budget governor ends the run, after the
spend. A state cycle contract stops the same loop at the step that
confirms the cycle. Then the seeded cases: seven planted stalls and
eight clean trajectories that look similar, including polling, a
single backtrack, and a refinement loop whose progress key moves.
Synthetic by construction. They show the detector catches the classes
it was built for, not how often real loops stall.

Run from the repo root:

    python3 examples/stall.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    BudgetLimits,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    detect_stalls,
    evaluate_stall_detector,
    no_repeated_tool,
    no_state_cycle,
)


def oscillating(state, i):
    if i % 2 == 0:
        state["phase"] = "searched"
        return StepOutcome(state, tool="search", tokens=500)
    state["phase"] = "summarised"
    return StepOutcome(state, tool="summarise", tokens=500)


def main():
    budget = BudgetLimits(max_tokens=10000)
    print("Alternating loop, repetition contract only:")
    config = LoopConfig(
        max_steps=50,
        trajectory_contracts=[no_repeated_tool(1)],
        budget=budget,
    )
    result = LoopRunner(config).run(oscillating, {"phase": "start"})
    print(result.summary())
    print(detect_stalls(result).summary())
    print()

    print("Same loop, state cycle contract added:")
    config = LoopConfig(
        max_steps=50,
        trajectory_contracts=[no_repeated_tool(1), no_state_cycle()],
        budget=budget,
    )
    result = LoopRunner(config).run(oscillating, {"phase": "start"})
    print(result.summary())
    print()

    result = evaluate_stall_detector()
    print(
        "Seeded cases: %d of %d planted stalls detected, "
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
