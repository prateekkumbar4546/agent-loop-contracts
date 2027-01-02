"""Tensor parallel sequence parallel example.

Four ranks each hold a partial for an eight token
sequence. A reduce-scatter leaves each rank the sum
over ranks of its own two token shard; claiming the
full summed sequence instead is an all-reduce result
replicated on every rank, and is refused by name.
The correct shards are accepted with their arithmetic
recomputed, an all-gather rebuilds the sequence in
rank order, and the seeded cases then grade the
planted breaks.
"""

from agent_loop_contracts import (
    TensorParallelLedger,
    TensorParallelPolicy,
    all_gather_sequence,
    evaluate_tensor_parallel,
    reduce_scatter_shards,
)

PARTIALS = [
    [[(rank + 1) * 100 + token * 10 + dim + 0.5
      for dim in range(2)]
     for token in range(8)]
    for rank in range(4)]


def main():
    ledger = TensorParallelLedger(
        TensorParallelPolicy())
    shards = reduce_scatter_shards(PARTIALS)
    gathered = all_gather_sequence(shards)
    decision = ledger.audit_reduce_scatter(
        0, "run", 0, 0, "attn", PARTIALS,
        contributors=[0, 1, 2, 3],
        claimed_shards=[gathered] * 4)
    print("all-reduce claimed as reduce-scatter: "
          "allowed=%s [%s]"
          % (decision.allowed, decision.kind))
    decision = ledger.verify_reduce_scatter(
        0, "run", 0, 0, "attn", PARTIALS,
        contributors=[0, 1, 2, 3],
        claimed_shards=shards, claimed_bytes=24)
    print("reduce-scatter: allowed=%s [%s] %d tokens "
          "per shard, %d bytes per rank"
          % (decision.allowed, decision.kind,
             decision.shard_tokens,
             decision.bytes_per_rank))
    decision = ledger.verify_all_gather(
        1, "run", 0, 0, "attn", shards,
        claimed_gathered=gathered)
    print("all-gather: allowed=%s [%s] %d tokens "
          "rebuilt"
          % (decision.allowed, decision.kind,
             decision.sequence_length))
    decision = ledger.verify_finish(
        2, "run", claimed_blocks=1,
        claimed_collectives=2,
        claimed_bytes_total=48)
    print("finish: allowed=%s [%s] %d block(s)"
          % (decision.allowed, decision.kind,
             decision.completed_blocks))

    result = evaluate_tensor_parallel()
    print("seeded cases: caught %d, missed %d, false "
          "positives %d on %d clean"
          % (result["caught"], result["missed"],
             result["false_positives"],
             result["clean"]))


if __name__ == "__main__":
    main()
