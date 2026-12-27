"""Lease and fencing contract example.

Worker A leases a record and pauses past its expiry. Worker B takes
over at a higher fencing token and writes. A wakes up and tries to
write under its old token, and the ledger fences it out before the
write runs. Renewal after expiry is refused for the same reason:
lapsed authority must be re-acquired at a higher token. The seeded
cases then grade the planted breaks.
"""

from agent_loop_contracts import LeaseLedger, evaluate_leases


def main():
    ledger = LeaseLedger()
    first = ledger.acquire("record-1", "worker-a", 0, ttl_steps=2)
    print("worker-a acquires: allowed=%s token=%d"
          % (first.allowed, first.grant.fencing_token))
    held = ledger.acquire("record-1", "worker-b", 1)
    print("worker-b while live: allowed=%s [%s]"
          % (held.allowed, held.kind))
    takeover = ledger.acquire("record-1", "worker-b", 2, ttl_steps=5)
    print("worker-b after expiry: allowed=%s token=%d"
          % (takeover.allowed, takeover.grant.fencing_token))

    writes = []
    fresh = ledger.authorize_write(
        "record-1", "worker-b", 2, 3,
        apply=lambda: writes.append("worker-b"))
    print("worker-b writes: allowed=%s [%s]"
          % (fresh.allowed, fresh.kind))
    stale = ledger.authorize_write(
        "record-1", "worker-a", 1, 4,
        apply=lambda: writes.append("worker-a"))
    print("worker-a wakes and writes: allowed=%s [%s]"
          % (stale.allowed, stale.kind))
    print("writes that stood:", writes)

    renewed = ledger.renew("record-1", "worker-b", 2, 4, ttl_steps=5)
    print("worker-b renews before expiry: allowed=%s, live until "
          "step %d" % (renewed.allowed, renewed.grant.expires_step))
    lapsed = ledger.renew("record-1", "worker-b", 2, 9, ttl_steps=5)
    print("worker-b renews after expiry: allowed=%s [%s]"
          % (lapsed.allowed, lapsed.kind))
    print("seeded:", evaluate_leases())


if __name__ == "__main__":
    main()
