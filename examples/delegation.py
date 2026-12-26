"""Seeded delegation contract example.

A root loop may search, summarize, and send mail. It delegates the
research to a child whose grant allows search only, with 400 of the
root 1,000 token envelope reserved for it. The child reaching for
the mail tool rolls back, the same child searching inside its grant
stands, and two siblings each promised 700 tokens fail at the second
delegation, before either spends anything, because the envelope was
promised twice. Then the seeded cases: ten planted authority faults
caught, zero false positives on ten clean near misses. Synthetic by
construction. They show the rules behave as stated, not how often
real delegation widens.

Run from the repo root:

    python3 examples/delegation.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    DelegationGrant,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    check_delegation,
    delegation_contract,
    evaluate_delegation,
)

ROOT = DelegationGrant(
    name="root",
    tools=["search", "summarize", "send_email"],
    denied_tools=["delete_record"],
    max_tokens=1000,
    max_depth=2,
)
CHILD = ROOT.attenuate("researcher", tools=["search"], max_tokens=400)
INITIAL = {"delegated": False, "sent": False, "found": False}


def delegate_step(state, grant=CHILD, delegatee="researcher"):
    state["delegated"] = True
    return StepOutcome(
        state,
        tool="delegate",
        args={"delegatee": delegatee, "grant": grant.to_dict()},
        tokens=10,
    )


def child_escalates(state, i):
    if i == 0:
        return delegate_step(state)
    state["sent"] = True
    return StepOutcome(
        state, tool="send_email", args={"actor": "researcher"},
        tokens=10, done=True,
    )


def child_searches(state, i):
    if i == 0:
        return delegate_step(state)
    state["found"] = True
    return StepOutcome(
        state, tool="search", args={"actor": "researcher"},
        tokens=100, done=True,
    )


def siblings_overcommit(state, i):
    grant = ROOT.attenuate(
        "researcher" if i == 0 else "writer",
        tools=["search"],
        max_tokens=700,
    )
    return delegate_step(
        state, grant=grant, delegatee=grant.name
    )


def main():
    config = LoopConfig(trajectory_contracts=[delegation_contract(ROOT)])

    print("The research child reaches for the mail tool:")
    result = LoopRunner(config).run(child_escalates, dict(INITIAL))
    print(result.summary())
    print()

    print("The same child searching inside its grant:")
    result = LoopRunner(config).run(child_searches, dict(INITIAL))
    print(result.summary())
    print()
    print(check_delegation(result.trace(), [delegation_contract(ROOT)]).summary())
    print()

    print("Two siblings each promised 700 of 1,000 tokens:")
    result = LoopRunner(config).run(siblings_overcommit, dict(INITIAL))
    print(result.summary())
    print()
    print("Neither sibling spent anything. The second promise alone")
    print("broke the envelope, so it failed at the delegation step.")
    print()

    result = evaluate_delegation()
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
