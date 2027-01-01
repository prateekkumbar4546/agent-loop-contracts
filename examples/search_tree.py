"""Search tree contract example.

Two branches are expanded under a root and searched
under UCB selection. The first branch wins three
visits to one, finishing with the losing branch is
refused by name, finishing with the winner is accepted
with its margin recomputed, and the seeded cases then
grade the planted breaks.
"""

from agent_loop_contracts import (
    SearchLedger,
    SearchPolicy,
    evaluate_search_tree,
)


def build():
    return SearchLedger(SearchPolicy(
        exploration_c=1.0,
        max_simulations=20,
        max_depth=3,
        min_simulations_to_finish=4))


def searched(ledger):
    ledger.verify_open(0, "root", state_hash="state-root")
    ledger.verify_expand(1, "root", "a", "go-a",
                         prior=0.6, state_hash="state-a")
    ledger.verify_expand(2, "root", "b", "go-b",
                         prior=0.4, state_hash="state-b")
    ledger.verify_simulation(3, ["root", "a"], 1.0)
    ledger.verify_simulation(4, ["root", "b"], 0.0)
    decision = ledger.verify_select(
        5, "root", "a", based_on_simulations=2)
    print("selected: allowed=%s [%s] score %.4f"
          % (decision.allowed, decision.kind,
             decision.score))
    ledger.verify_simulation(6, ["root", "a"], 1.0)
    ledger.verify_simulation(7, ["root", "a"], 0.0)
    return ledger


def main():
    ledger = searched(build())
    decision = ledger.audit_finish(8, "b")
    print("finish with the loser: allowed=%s [%s]"
          % (decision.allowed, decision.kind))
    decision = ledger.verify_finish(
        8, "a", claimed_visits=3, claimed_margin=2)
    print("finish with the winner: allowed=%s [%s] "
          "visits %d, mean %.4f, margin %s"
          % (decision.allowed, decision.kind,
             decision.visits, decision.q_value,
             decision.margin))

    result = evaluate_search_tree()
    print("seeded cases: caught %d, missed %d, false "
          "positives %d on %d clean"
          % (result["caught"], result["missed"],
             result["false_positives"], result["clean"]))


if __name__ == "__main__":
    main()
