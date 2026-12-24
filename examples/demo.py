"""Runnable example: contracts, budget, rollback, eval compiler, diff.

Run from the repo root:

    python3 examples/demo.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    BudgetLimits,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    compile_trace,
    diff_trajectories,
    non_negative,
    run_suite,
    tool_before,
)


def order_agent(state, i):
    """A small order agent. Step 1 refunds more than the balance."""
    if i == 0:
        state["paid"] = True
        return StepOutcome(state, tool="pay", tokens=80)
    if i == 1:
        state["balance"] -= 150
        state["refunded"] = True
        return StepOutcome(state, tool="refund", tokens=120)
    state["shipped"] = True
    return StepOutcome(state, tool="ship", tokens=60, done=True)


def fixed_agent(state, i):
    """The same agent with the refund capped at the balance."""
    if state.get("paid") and not state.get("refunded"):
        state["balance"] -= min(150, state["balance"])
        state["refunded"] = True
        return StepOutcome(state, tool="refund", tokens=120)
    state["shipped"] = True
    return StepOutcome(state, tool="ship", tokens=60, done=True)


def main():
    contracts = [non_negative("balance")]
    config = LoopConfig(
        contracts=contracts,
        trajectory_contracts=[tool_before("pay", "ship")],
        budget=BudgetLimits(max_tokens=1000, max_cost_usd=1.0),
    )
    initial = {"balance": 100, "paid": False, "refunded": False, "shipped": False}

    result = LoopRunner(config).run(order_agent, initial)
    print("Contracted run:")
    print(result.summary())
    print()

    cases = compile_trace(result)
    print("Compiled %d regression case(s) from the failure trace:" % len(cases))
    for case in cases:
        print(" ", case.name, "->", case.violated_contracts)
    print()

    report = run_suite(cases, fixed_agent, contracts)
    print(
        "Fixed agent against compiled cases: %d of %d passed"
        % (report["passed"], report["total"])
    )
    print()

    fixed_result = LoopRunner(config).run(
        lambda state, i: order_agent(state, i) if i == 0 else fixed_agent(state, i),
        initial,
    )
    print("Trajectory diff, broken run vs fixed run:")
    print(diff_trajectories(result, fixed_result).summary())
    print()
    print("Trace JSON (first 400 chars):")
    print(json.dumps(result.trace(), indent=2)[:400])


if __name__ == "__main__":
    main()
