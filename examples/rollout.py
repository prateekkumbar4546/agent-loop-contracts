"""Group-relative post-training rollout contract example.

A trainer samples four completions per prompt, seals the
group, and trains on it while it is fresh. A second group is
sampled, the policy then moves three versions on, and the
update that tries to train on the stale group is refused by
name. A flat group where every reward is identical is sealed
and skipped, because it carries no signal. The seeded cases
then grade the planted breaks.
"""

from agent_loop_contracts import (
    RolloutLedger,
    RolloutPolicy,
    evaluate_rollouts,
)


def fill(trainer, group_id, start, rewards):
    trainer.begin_group(group_id, start)
    for offset, reward in enumerate(rewards):
        trainer.record_rollout(
            group_id, "%s-r%d" % (group_id, offset),
            start + 1 + offset, reward, tokens=100)
    return trainer.seal_group(group_id, start + 1 + len(rewards))


def main():
    policy = RolloutPolicy(
        group_size=4, max_policy_lag=1,
        max_kl_per_update=0.02, advantage_clip=1.5,
        reward_min=0.0, reward_max=1.0,
        max_truncated_share=0.25)
    trainer = RolloutLedger(policy)

    sealed = fill(trainer, "fresh", 0, (0, 0, 1, 1))
    print("fresh group sealed: mean=%.2f std=%.2f "
          "advantages=%s" % (sealed.mean_reward,
                             sealed.reward_std,
                             sealed.advantages))
    decision = trainer.apply_update(
        6, ["fresh"], kl=0.01, new_policy_version=1)
    print("train on fresh group: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    fill(trainer, "stale", 7, (0, 1, 0, 1))
    trainer.advance_policy(4, 13)
    decision = trainer.apply_update(14, ["stale"], kl=0.01)
    print("train on stale group at version 4: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    sealed = fill(trainer, "flat", 15, (0.5, 0.5, 0.5, 0.5))
    print("flat group sealed: std=%.2f advantages=%s"
          % (sealed.reward_std, sealed.advantages))
    decision = trainer.apply_update(21, ["flat"], kl=0.01)
    print("train on flat group: allowed=%s [%s]"
          % (decision.allowed, decision.kind))
    print("seeded:", evaluate_rollouts())


if __name__ == "__main__":
    main()
