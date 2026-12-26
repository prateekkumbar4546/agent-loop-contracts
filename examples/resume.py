"""Seeded checkpoint and resume contract example.

A run is checkpointed at balance 60, step 2, with 800 of 1,000
tokens spent and charge-1 already standing. It restarts from
balance 100, as if the reservation never happened, and refunds 80:
the resume contract rolls that back. Resuming from the checkpoint
state, a 40 refund stands. Grading the split run end to end then
shows the checkpoint matching the first segment and the resumed
segment continuing it. Then the seeded cases: twelve planted resume
faults caught, zero false positives on twelve clean near misses.
Synthetic by construction. They show the rules behave as stated,
not how often real resumes drift.

Run from the repo root:

    python3 examples/resume.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    Checkpoint,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    check_resume_equivalence,
    evaluate_resume,
    resume_contract,
)

CHECKPOINT = Checkpoint.capture(
    run_id="order-7",
    next_step=2,
    state={"balance": 60, "paid": True, "refunded": False},
    tokens_spent=800,
    cost_spent_usd=0.8,
    effect_keys=("charge-1",),
)
CONFIG = LoopConfig(
    trajectory_contracts=[
        resume_contract(CHECKPOINT, max_total_tokens=1000)
    ]
)


def refund(amount):
    def step(state, i):
        state["balance"] -= amount
        state["refunded"] = True
        return StepOutcome(
            state,
            tool="refund",
            args={"idempotency_key": "refund-1"},
            tokens=100,
            done=True,
        )

    return step


def main():
    print("The restart restores balance 100 and refunds 80:")
    drifted = {"balance": 100, "paid": True, "refunded": False}
    result = LoopRunner(CONFIG).run(refund(80), drifted)
    print(result.summary())
    print()

    print("Resuming from the checkpoint state, a 40 refund stands:")
    exact = {"balance": 60, "paid": True, "refunded": False}
    result = LoopRunner(CONFIG).run(refund(40), exact)
    print(result.summary())
    print()

    before = [
        {
            "index": 0, "tool": "pay",
            "args": {"idempotency_key": "charge-1"},
            "state_before": {"balance": 100, "paid": False,
                             "refunded": False},
            "state_after": {"balance": 100, "paid": True,
                            "refunded": False},
            "tokens": 500, "cost_usd": 0.5, "status": "accepted",
        },
        {
            "index": 1, "tool": "reserve", "args": {},
            "state_before": {"balance": 100, "paid": True,
                             "refunded": False},
            "state_after": {"balance": 60, "paid": True,
                            "refunded": False},
            "tokens": 300, "cost_usd": 0.3, "status": "accepted",
        },
    ]
    resumed = [
        {
            "index": 2, "tool": "refund",
            "args": {"idempotency_key": "refund-1"},
            "state_before": {"balance": 60, "paid": True,
                             "refunded": False},
            "state_after": {"balance": 20, "paid": True,
                            "refunded": True},
            "tokens": 100, "cost_usd": 0.1, "status": "accepted",
        },
    ]
    print("The whole split run, graded for equivalence:")
    report = check_resume_equivalence(
        before, CHECKPOINT, resumed, max_total_tokens=1000
    )
    print(report.summary())
    print()

    result = evaluate_resume()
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
