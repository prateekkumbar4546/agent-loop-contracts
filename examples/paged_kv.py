"""Paged KV contract example.

One sequence opens with twenty tokens in two blocks
and forks, so both tables name the same partly filled
last block. Appending to the fork in place is refused
by name, appending with a copy-on-write replacement
block is accepted, and the seeded cases then grade
the planted breaks.
"""

from agent_loop_contracts import (
    PagedKvLedger,
    PagedKvPolicy,
    evaluate_paged_kv,
)


def main():
    ledger = PagedKvLedger(PagedKvPolicy(
        block_size_tokens=16, num_blocks=8,
        reserve_blocks=1))
    ledger.verify_open(0, "a", 20, [0, 1])
    ledger.verify_fork(1, "a", "b")
    decision = ledger.audit_append(2, "b", 1, [])
    print("append in place: allowed=%s [%s]"
          % (decision.allowed, decision.kind))
    decision = ledger.verify_append(
        2, "b", 1, [], copy_block_id=2)
    print("copy on write: allowed=%s [%s] table %s, "
          "%d free, %d shared"
          % (decision.allowed, decision.kind,
             decision.block_table, decision.free_blocks,
             decision.shared_blocks))
    ledger.verify_finish(3, "a")
    ledger.verify_finish(4, "b")
    decision = ledger.verify_close(5)
    print("close drained pool: allowed=%s [%s] %d free"
          % (decision.allowed, decision.kind,
             decision.free_blocks))

    result = evaluate_paged_kv()
    print("seeded cases: caught %d, missed %d, false "
          "positives %d on %d clean"
          % (result["caught"], result["missed"],
             result["false_positives"], result["clean"]))


if __name__ == "__main__":
    main()
