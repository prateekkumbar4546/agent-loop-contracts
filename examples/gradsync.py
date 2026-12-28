"""Data-parallel gradient synchronisation contract example.

Four ranks train on uneven shards of 30, 10, 10, and 10
samples. With uncorrected scales and a mean all-reduce, a
sample on a small shard counts three times a sample on the
large shard, and the seal is refused by name. Corrected
scales seal with every sample counting alike. A second step
missing one rank cannot seal as a full batch, and a gradient
computed at the previous weight version is refused as
stale. The seeded cases then grade the planted breaks.
"""

from agent_loop_contracts import (
    GradientSyncLedger,
    GradientSyncPolicy,
    evaluate_gradient_sync,
)


def fill(sync, step_id, start, counts, version, scales=None):
    sync.begin_step(step_id, start)
    at = start + 1
    for rank, count in enumerate(counts):
        sync.contribute(
            step_id, rank, at, version, count,
            scale=(scales or [1.0] * len(counts))[rank])
        at += 1
    return at


def main():
    sync = GradientSyncLedger(GradientSyncPolicy(world_size=4))
    counts = (30, 10, 10, 10)
    at = fill(sync, 0, 0, counts, version=0)
    decision = sync.seal_step(0, at)
    print("uneven shards, uncorrected: allowed=%s [%s] "
          "rank %d effective %.3f, declared %.3f"
          % (decision.allowed, decision.kind, decision.rank,
             decision.effective_weight,
             decision.expected_weight))

    sync = GradientSyncLedger(GradientSyncPolicy(world_size=4))
    at = fill(sync, 0, 0, counts, version=0,
              scales=[4.0 * count / 60 for count in counts])
    decision = sync.seal_step(
        0, at, claimed_total_samples=60,
        claimed_new_weight_version=1)
    print("corrected scales: allowed=%s [%s] samples=%d "
          "weights now at version %d"
          % (decision.allowed, decision.kind,
             decision.total_samples,
             decision.current_weight_version))

    at = fill(sync, 1, at + 1, (10, 10, 10), version=1)
    decision = sync.seal_step(1, at)
    print("three of four ranks: allowed=%s [%s] missing=%s"
          % (decision.allowed, decision.kind,
             list(decision.missing)))
    decision = sync.contribute(1, 3, at + 1, 0, 10)
    print("missing rank, stale gradient: allowed=%s [%s]"
          % (decision.allowed, decision.kind))
    print("seeded:", evaluate_gradient_sync())


if __name__ == "__main__":
    main()
