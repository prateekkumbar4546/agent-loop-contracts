"""Seeded coverage example: contracts a suite never actually exercises.

Six contracts, two runs. One contract fires, one holds under pressure,
and four only pass vacuously for four different reasons: a tautology,
a guard key no state carries, a tool that never runs, and a step
limit far above anything the runs reach. A third run is denied by the
budget governor before grading, so its postconditions and trajectory
contracts are never checked at all.

Run from the repo root:

    python3 examples/coverage.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    BudgetLimits,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    compile_trace,
    contract_coverage,
    invariant,
    max_steps,
    non_negative,
    post,
    suite_coverage,
    tool_before,
    unchanged,
)

CONTRACTS = [
    non_negative("balance"),
    unchanged("account_id"),
    invariant("always_ok", lambda s: True),
    post(
        "receipt",
        lambda before, after: (not after.get("charged"))
        or bool(after.get("receipt_id"))
        or "charged without a receipt",
    ),
]
TRAJECTORY = [tool_before("pay", "ship"), max_steps(50)]
INITIAL = {"balance": 100, "paid": False, "account_id": "a1"}


def refund_agent(state, i):
    if i == 0:
        state["paid"] = True
        return StepOutcome(state, tool="pay", tokens=10)
    state["balance"] -= 150
    return StepOutcome(state, tool="refund", tokens=10, done=True)


def pay_agent(state, i):
    state["paid"] = True
    return StepOutcome(state, tool="pay", tokens=10, done=True)


def main():
    config = LoopConfig(contracts=CONTRACTS, trajectory_contracts=TRAJECTORY)
    broken = LoopRunner(config).run(refund_agent, dict(INITIAL))
    clean = LoopRunner(config).run(pay_agent, dict(INITIAL))

    print("Coverage over the broken and clean runs:")
    print(contract_coverage(CONTRACTS, [broken, clean], TRAJECTORY).summary())
    print()

    denied_config = LoopConfig(
        contracts=CONTRACTS,
        trajectory_contracts=TRAJECTORY,
        budget=BudgetLimits(max_tokens=5),
    )
    denied = LoopRunner(denied_config).run(pay_agent, dict(INITIAL))
    print("Coverage over one budget-denied run (status %s):" % denied.status)
    print(contract_coverage(CONTRACTS, denied, TRAJECTORY).summary())
    print()

    cases = compile_trace(broken)
    print("Eval suite compiled from the broken run:")
    print(suite_coverage(cases, CONTRACTS, TRAJECTORY).summary())


if __name__ == "__main__":
    main()
