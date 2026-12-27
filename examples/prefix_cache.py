"""KV prefix cache fairness contract example.

Two tenants share one prefix cache. Tenant-b cannot evict
tenant-a's pinned system prefix, earns no credit for claiming
reuse that overstates the hit, and does earn tenant-a exact
credit for a real cross-tenant hit. A third tenant then
admits with a fair eviction plan that takes from the tenant
furthest above its guaranteed floor. The seeded cases then
grade the planted breaks.
"""

from agent_loop_contracts import (
    PrefixCacheLedger,
    PrefixCachePolicy,
    evaluate_prefix_cache,
)


def main():
    policy = PrefixCachePolicy(
        capacity_blocks=100, tenant_quota_blocks=60,
        guaranteed_blocks=20, max_pinned_share=0.3,
        max_wait_steps=2, tokens_per_block=16)
    cache = PrefixCacheLedger(policy)

    cache.admit("tenant-a", "sys", 20, 0, pinned=True)
    cache.admit("tenant-a", "docs", 20, 1)
    cache.admit("tenant-b", "big", 40, 2)
    print("resident blocks:", cache.snapshot()["tenant_blocks"])

    decision = cache.evict("sys", 3, tenant="tenant-b")
    print("tenant-b evicts pinned sys: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    decision = cache.reuse("tenant-b", "sys", 4, 320,
                           claimed_credit=640)
    print("tenant-b overclaims reuse credit: allowed=%s [%s]"
          % (decision.allowed, decision.kind))
    decision = cache.reuse("tenant-b", "sys", 5, 320,
                           claimed_credit=320)
    print("tenant-b reuses sys honestly: allowed=%s "
          "credit to tenant-a=%d"
          % (decision.allowed, cache.credit_of("tenant-a")))

    decision = cache.admit("tenant-c", "fresh", 40, 6,
                           evict=True)
    print("tenant-c admits with fair eviction: allowed=%s "
          "evicted=%s resident=%s"
          % (decision.allowed, list(decision.evicted),
             cache.snapshot()["tenant_blocks"]))
    print("seeded:", evaluate_prefix_cache())


if __name__ == "__main__":
    main()
