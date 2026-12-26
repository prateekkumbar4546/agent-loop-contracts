"""Seeded contract composition example.

A refund is allowed with customer approval or with a manager
override. A plain contract list demands both and blocks the
legitimate override path. An any_of composite names the
alternatives: the override alone stands, neither path rolls
back, and the failure message names both paths. Then a quorum,
a guarded rule, and the seeded cases: eight composites that
must fail and eight near misses that pass. Synthetic by
construction. They show the composition rules behave as stated,
not how often real policies need them.

Run from the repo root:

    python3 examples/compose.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts import (  # noqa: E402
    LoopConfig,
    LoopRunner,
    StepOutcome,
    any_of,
    at_least,
    evaluate_composition,
    implies,
    invariant,
)


def approved_path(state):
    if state.get("refunded") and not state.get("approved"):
        return "refunded without customer approval"
    return True


def override_path(state):
    if state.get("refunded") and not state.get("override"):
        return "refunded without manager override"
    return True


def refund_anyway(state, i):
    state["refunded"] = True
    return StepOutcome(state, tool="refund", tokens=100, done=True)


def flag(key):
    return invariant(key, lambda s: bool(s.get(key)) or "%s is not set" % key)


def main():
    refund_path = any_of(
        invariant("approved_path", approved_path),
        invariant("override_path", override_path),
        name="refund_path",
    )
    config = LoopConfig(contracts=[refund_path])

    print("Refund with neither approval path:")
    result = LoopRunner(config).run(
        refund_anyway,
        {"approved": False, "override": False, "refunded": False},
    )
    print(result.summary())
    print()
    print("Refund on the manager override path alone:")
    result = LoopRunner(config).run(
        refund_anyway,
        {"approved": False, "override": True, "refunded": False},
    )
    print(result.summary())
    print()
    print("Which alternative failed, as a tree:")
    tree = refund_path.explain(
        {"approved": False, "override": True, "refunded": True}
    )
    for child in tree["children"]:
        print(
            "  %s: passed=%s %s"
            % (child["name"], child["passed"], child["message"] or "")
        )
    print()

    quorum = at_least(2, flag("identity"), flag("standing"), flag("no_dispute"))
    state = {"identity": True, "standing": True, "no_dispute": False}
    print("Quorum of two from three, met exactly:", quorum.check(state) is None)
    state["standing"] = False
    print("Quorum one short:", quorum.check(state).message)
    print()

    shipped_paid = implies(flag("shipped"), flag("paid"))
    print(
        "Guarded rule, not shipped yet:",
        shipped_paid.check({"shipped": False, "paid": False}) is None,
    )
    print(
        "Guarded rule, shipped but unpaid:",
        shipped_paid.check({"shipped": True, "paid": False}).message,
    )
    print()

    result = evaluate_composition()
    print(
        "Seeded cases: %d of %d planted composites failed as required, "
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
