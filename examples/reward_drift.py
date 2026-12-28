"""Reward model score drift contract example.

Two frozen anchors are registered at calibration. A first
window seals as the baseline. In the second window the
proxy mean climbs and the held-out proxy score climbs with
it, but the held-out reference score does not move, so the
seal is refused as a Goodhart gap: the policy learned the
scorer, not the task. A third shape shows the scorer itself
moving, with both anchors drifting up together. The seeded
cases then grade the planted breaks.
"""

from agent_loop_contracts import (
    RewardDriftLedger,
    RewardDriftPolicy,
    evaluate_reward_drift,
)


def fill(ledger, window_id, start, anchor_scores=(0.2, 0.8),
         policy_scores=(0.4, 0.6), heldout=(0.5, 0.5)):
    ledger.begin_window(window_id, start)
    at = start + 1
    for anchor_id, score in zip(("a-low", "a-high"),
                                anchor_scores):
        ledger.record_score(window_id, anchor_id, at, "anchor",
                            score, reward_model_version="rm-1")
        at += 1
    for offset, score in enumerate(policy_scores):
        ledger.record_score(window_id, "p%d" % offset, at,
                            "policy", score,
                            reward_model_version="rm-1")
        at += 1
    ledger.record_score(window_id, "h0", at, "heldout",
                        heldout[0], reference_score=heldout[1],
                        reward_model_version="rm-1")
    return at + 1


def make_ledger():
    ledger = RewardDriftLedger(RewardDriftPolicy(
        max_anchor_mean_drift=0.1, min_policy_samples=2,
        min_heldout_samples=1, max_goodhart_gap=0.2,
        reward_min=0.0, reward_max=1.0))
    ledger.register_anchor("a-low", 0, 0.2,
                           reward_model_version="rm-1")
    ledger.register_anchor("a-high", 1, 0.8,
                           reward_model_version="rm-1")
    return ledger


def main():
    ledger = make_ledger()
    at = fill(ledger, 0, 2)
    decision = ledger.seal_window(0, at)
    print("baseline window: allowed=%s [%s] policy mean %.2f"
          % (decision.allowed, decision.kind,
             decision.policy_mean))

    at = fill(ledger, 1, at + 1, policy_scores=(0.7, 0.9),
              heldout=(0.9, 0.5))
    decision = ledger.seal_window(1, at)
    print("proxy up, reference flat: allowed=%s [%s] "
          "Goodhart gap %.2f, reference gain %.2f"
          % (decision.allowed, decision.kind,
             decision.goodhart_gap, decision.reference_gain))

    ledger = make_ledger()
    at = fill(ledger, 0, 2, anchor_scores=(0.35, 0.95))
    decision = ledger.seal_window(0, at)
    print("anchors drift together: allowed=%s [%s] "
          "anchor mean drift %.2f"
          % (decision.allowed, decision.kind,
             decision.anchor_mean_drift))
    print("seeded:", evaluate_reward_drift())


if __name__ == "__main__":
    main()
