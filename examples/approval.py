"""Approval contract example.

A manager approves one charge of 50 against a balance of 100. The
ledger refuses a charge of 500 without burning the grant, allows
the approved charge once, and refuses to spend the same consent a
second time. The seeded cases then grade the planted breaks.
"""

from agent_loop_contracts import (
    ApprovalLedger,
    evaluate_approvals,
    issue_approval,
)


def main():
    grant = issue_approval(
        "manager", "charge", {"amount": 50, "account": "a1"},
        requester="loop", approval_id="appr-example",
        state={"balance": 100}, bound_keys=["balance"], ttl_steps=5)
    print("grant:", grant.to_dict())
    ledger = ApprovalLedger([grant], protected_tools=["charge"])
    attempts = [
        ({"amount": 500, "account": "a1"}, {"balance": 100}, 0),
        ({"amount": 50, "account": "a1"}, {"balance": 20}, 1),
        ({"amount": 50, "account": "a1"}, {"balance": 100}, 2),
        ({"amount": 50, "account": "a1"}, {"balance": 100}, 3),
    ]
    for args, state, step in attempts:
        decision = ledger.authorize("charge", args, state=state,
                                    step_index=step)
        print("step %d amount %d balance %d: allowed=%s [%s]"
              % (step, args["amount"], state["balance"],
                 decision.allowed, decision.kind))
    print("seeded:", evaluate_approvals())


if __name__ == "__main__":
    main()
