"""KV prefix cache fairness contracts for multi-tenant serving.

A shared prefix cache is where one tenant quietly taxes every
other tenant. A tenant that admits prefixes without a quota
fills the cache, a naive eviction policy then throws out a
prefix another tenant has pinned or is actively decoding from,
reuse credit gets claimed for hits that never happened, and a
small tenant whose admission was refused once waits forever
while larger tenants keep arriving. Each event looks like
ordinary cache management. The harm is in who pays.

``PrefixCachePolicy`` declares the fairness shape in cache
blocks, the unit paged KV allocators already count in: total
capacity, a per-tenant quota (absolute blocks, a share of
capacity, or both), a guaranteed floor of resident blocks no
other tenant may evict a tenant below, a cap on the pinned
share of capacity so pinning cannot become a land grab, an
optional starvation bound on how many steps a refused tenant
may wait while others consume the space it needs, and an
optional tokens-per-block figure that bounds any single reuse
claim by the size of the prefix it claims to reuse.

``PrefixCacheLedger`` is the live gate. ``admit`` refuses a
prefix that breaks the tenant quota, the pinned cap, or
capacity, and with ``evict=True`` it first applies a fair
eviction plan: the admitting tenant's own least recently used
prefixes go first, then prefixes from the tenant furthest
above its guaranteed floor, least recently used first within
a tenant. Pinned prefixes and prefixes with in-flight uses
are never eviction candidates, and no plan evicts another
tenant below its floor. ``evict`` applies the same rules to
one named prefix. ``pin`` and ``unpin`` manage protection,
``begin_use`` and ``end_use`` hold an in-flight reference
count, and ``reuse`` records a cache hit: the reusing tenant
saves the tokens, and when the prefix belongs to another
tenant the owner earns reuse credit for exactly those tokens.
Self reuse earns no credit, so a tenant cannot farm credit
from its own prefix. A claimed credit that does not match the
computed credit is refused by name. An admission refused for
capacity starts a wait; once the wait passes the starvation
bound, admissions by other tenants that would consume the
space the waiter needs are refused until the waiter is
admitted or cancels its wait.

``check_prefix_cache`` grades a recorded run, trace, or record
list after the fact. Records name ``admit_prefix``,
``evict_prefix``, ``pin_prefix``, ``unpin_prefix``,
``begin_prefix_use``, ``end_prefix_use``, ``reuse_prefix``,
``remove_prefix``, or ``cancel_prefix_wait``, or carry an
``action`` of admit, evict, pin, unpin, begin_use, end_use,
reuse, remove, or cancel_wait in ``args``, nested under
``args["prefix_cache"]`` or flat. Findings name the failure,
and ``prefix_cache_contract`` packages the grading as a
trajectory contract.

Honest limits. Blocks are counted as declared; this does not
see allocator fragmentation, block sharing between prefixes
with a common ancestor, copy-on-write splits, or quantization
metadata, so a declared block count that does not match the
server misstates residency with complete confidence. Tenant
names, pin state, and in-flight counts are trusted as
recorded; wire them to server state, not to tenant claims.
Reuse credit is accounting, not payment: it proves the books
balance, not that credit is worth anything or that a hit
actually saved the latency the tokens imply. The starvation
bound counts steps, not wall time, and it only refuses
admissions that consume space a waiter needs; it cannot make
a waiter retry, and a waiter that never returns blocks space
until it cancels. Fair eviction here is max-min over declared
floors, not a claim about optimal hit rate; a workload where
one tenant's prefixes are genuinely hotter will lose hits to
the floor, and that trade is the policy working as declared.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")

ACTIONS = ("admit", "evict", "pin", "unpin", "begin_use",
           "end_use", "reuse", "remove", "cancel_wait")

_TOOL_ACTIONS = {
    "admit_prefix": "admit",
    "evict_prefix": "evict",
    "pin_prefix": "pin",
    "unpin_prefix": "unpin",
    "begin_prefix_use": "begin_use",
    "end_prefix_use": "end_use",
    "reuse_prefix": "reuse",
    "remove_prefix": "remove",
    "cancel_prefix_wait": "cancel_wait",
}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_share(value: Any) -> bool:
    return isinstance(value, (int, float)) \
        and not isinstance(value, bool) \
        and math.isfinite(value) and 0 < value <= 1


def _fingerprint(contents: dict) -> str:
    material = repr(_canonical(contents))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class PrefixCachePolicy:
    """The declared fairness shape of one shared prefix cache.

    ``capacity_blocks`` is the whole cache. ``tenant_quota_blocks``
    and ``max_tenant_share`` cap one tenant's resident blocks,
    the tighter of the two when both are set.
    ``guaranteed_blocks`` is the floor other tenants may not
    evict a tenant below. ``max_pinned_share`` caps pinned
    blocks as a share of capacity. ``max_wait_steps`` bounds
    how long a capacity-refused tenant waits before other
    admissions stop consuming the space it needs.
    ``tokens_per_block`` bounds a reuse claim by prefix size.
    """

    capacity_blocks: int
    tenant_quota_blocks: Optional[int] = None
    max_tenant_share: Optional[float] = None
    guaranteed_blocks: int = 0
    max_pinned_share: Optional[float] = None
    max_wait_steps: Optional[int] = None
    tokens_per_block: Optional[int] = None

    def __post_init__(self):
        if not _is_int(self.capacity_blocks) \
                or self.capacity_blocks < 1:
            raise ValueError(
                "capacity_blocks must be an integer >= 1")
        if self.tenant_quota_blocks is not None and (
                not _is_int(self.tenant_quota_blocks)
                or self.tenant_quota_blocks < 1):
            raise ValueError(
                "tenant_quota_blocks must be an integer >= 1 "
                "or None")
        for label in ("max_tenant_share", "max_pinned_share"):
            value = getattr(self, label)
            if value is not None and not _is_share(value):
                raise ValueError(
                    "%s must be a number in (0, 1] or None" % label)
        if not _is_int(self.guaranteed_blocks) \
                or self.guaranteed_blocks < 0:
            raise ValueError(
                "guaranteed_blocks must be an integer >= 0")
        if self.guaranteed_blocks > self.capacity_blocks:
            raise ValueError(
                "guaranteed_blocks cannot exceed capacity_blocks")
        quota = self.tenant_quota
        if quota is not None and self.guaranteed_blocks > quota:
            raise ValueError(
                "guaranteed_blocks cannot exceed the tenant quota")
        if self.max_tenant_share is not None and int(
                self.capacity_blocks * self.max_tenant_share) < 1:
            raise ValueError(
                "max_tenant_share leaves a tenant quota below "
                "one block")
        if self.max_wait_steps is not None and (
                not _is_int(self.max_wait_steps)
                or self.max_wait_steps < 0):
            raise ValueError(
                "max_wait_steps must be an integer >= 0 or None")
        if self.tokens_per_block is not None and (
                not _is_int(self.tokens_per_block)
                or self.tokens_per_block < 1):
            raise ValueError(
                "tokens_per_block must be an integer >= 1 or None")

    @property
    def tenant_quota(self) -> Optional[int]:
        caps = []
        if self.tenant_quota_blocks is not None:
            caps.append(self.tenant_quota_blocks)
        if self.max_tenant_share is not None:
            caps.append(int(self.capacity_blocks
                            * self.max_tenant_share))
        return min(caps) if caps else None

    @property
    def pinned_cap(self) -> Optional[int]:
        if self.max_pinned_share is None:
            return None
        return int(self.capacity_blocks * self.max_pinned_share)

    def to_dict(self) -> dict:
        contents = {
            "capacity_blocks": self.capacity_blocks,
            "tenant_quota_blocks": self.tenant_quota_blocks,
            "max_tenant_share": self.max_tenant_share,
            "guaranteed_blocks": self.guaranteed_blocks,
            "max_pinned_share": self.max_pinned_share,
            "max_wait_steps": self.max_wait_steps,
            "tokens_per_block": self.tokens_per_block,
        }
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "PrefixCachePolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        fields = ("capacity_blocks", "tenant_quota_blocks",
                   "max_tenant_share", "guaranteed_blocks",
                   "max_pinned_share", "max_wait_steps",
                   "tokens_per_block")
        unknown = set(data) - set(fields) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        if "capacity_blocks" not in data:
            raise ValueError("policy needs capacity_blocks")
        contents = {name: data.get(name) for name in fields}
        if contents["guaranteed_blocks"] is None:
            contents["guaranteed_blocks"] = 0
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != _fingerprint(
                {name: contents[name] for name in fields}):
            raise ValueError(
                "policy fingerprint does not match its contents")
        return cls(**contents)


@dataclass(frozen=True)
class CachePrefix:
    """One resident prefix, as the ledger currently holds it."""

    prefix_id: str
    tenant: str
    blocks: int
    pinned: bool = False
    in_flight: int = 0
    admitted_step: int = 0
    last_used_step: int = 0
    hits: int = 0

    def to_dict(self) -> dict:
        return {"prefix_id": self.prefix_id, "tenant": self.tenant,
                "blocks": self.blocks, "pinned": self.pinned,
                "in_flight": self.in_flight,
                "admitted_step": self.admitted_step,
                "last_used_step": self.last_used_step,
                "hits": self.hits}


@dataclass
class _Entry:
    prefix_id: str
    tenant: str
    blocks: int
    pinned: bool = False
    in_flight: int = 0
    admitted_step: int = 0
    last_used_step: int = 0
    hits: int = 0

    def snapshot(self) -> CachePrefix:
        return CachePrefix(
            self.prefix_id, self.tenant, self.blocks, self.pinned,
            self.in_flight, self.admitted_step,
            self.last_used_step, self.hits)


@dataclass(frozen=True)
class PrefixCacheFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    tenant: Optional[str] = None
    prefix_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "tenant": self.tenant,
                "prefix_id": self.prefix_id, "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class PrefixCacheDecision:
    """The verdict for one cache action.

    ``resident_blocks`` and ``free_blocks`` describe the cache
    after the decision, ``tenant_blocks`` the acting tenant's
    residency, ``evicted`` the prefixes an admitting eviction
    plan removed, and ``credit_tokens`` the reuse credit this
    action earned the prefix owner.
    """

    allowed: bool
    kind: str
    message: str
    tenant: Optional[str] = None
    prefix_id: Optional[str] = None
    blocks: int = 0
    resident_blocks: int = 0
    free_blocks: int = 0
    tenant_blocks: int = 0
    evicted: tuple = ()
    credit_tokens: int = 0
    waiting_tenants: tuple = ()

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message, "tenant": self.tenant,
                "prefix_id": self.prefix_id,
                "blocks": self.blocks,
                "resident_blocks": self.resident_blocks,
                "free_blocks": self.free_blocks,
                "tenant_blocks": self.tenant_blocks,
                "evicted": list(self.evicted),
                "credit_tokens": self.credit_tokens,
                "waiting_tenants": list(self.waiting_tenants)}


@dataclass
class PrefixCacheReport:
    verdict: str
    findings: tuple = ()
    actions_checked: int = 0
    admitted: int = 0
    evictions: int = 0
    evicted_blocks: int = 0
    reuse_hits: int = 0
    credit_tokens: int = 0
    capacity_blocks: int = 0
    final_resident_blocks: int = 0
    final_free_blocks: int = 0
    tenant_blocks: dict = field(default_factory=dict)
    tenant_credit: dict = field(default_factory=dict)
    tenant_saved_tokens: dict = field(default_factory=dict)
    waiting_tenants: tuple = ()

    @property
    def ok(self) -> bool:
        return self.verdict == "ok" and not any(
            f.severity == "error" for f in self.findings)

    @property
    def errors(self) -> list:
        return [f for f in self.findings if f.severity == "error"]

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ok": self.ok,
                "findings": [f.to_dict() for f in self.findings],
                "actions_checked": self.actions_checked,
                "admitted": self.admitted,
                "evictions": self.evictions,
                "evicted_blocks": self.evicted_blocks,
                "reuse_hits": self.reuse_hits,
                "credit_tokens": self.credit_tokens,
                "capacity_blocks": self.capacity_blocks,
                "final_resident_blocks":
                    self.final_resident_blocks,
                "final_free_blocks": self.final_free_blocks,
                "tenant_blocks": dict(self.tenant_blocks),
                "tenant_credit": dict(self.tenant_credit),
                "tenant_saved_tokens":
                    dict(self.tenant_saved_tokens),
                "waiting_tenants": list(self.waiting_tenants)}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "actions checked: %d, admitted: %d, evictions: %d "
            "(%d block(s)), reuse hits: %d, credit tokens: %d"
            % (self.actions_checked, self.admitted,
               self.evictions, self.evicted_blocks,
               self.reuse_hits, self.credit_tokens),
            "cache: capacity %d block(s), resident %d, free %d, "
            "tenants %s" % (
                self.capacity_blocks, self.final_resident_blocks,
                self.final_free_blocks,
                self.tenant_blocks or "none"),
        ]
        if self.waiting_tenants:
            lines.append("waiting tenants: %s"
                         % ", ".join(self.waiting_tenants))
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity, finding.kind,
                finding.message))
        return "\n".join(lines)


class PrefixCacheLedger:
    """The live gate for one shared prefix cache.

    Every method takes the current step index; the step clock
    only moves forward, so a stale clock cannot make a wait
    look young again. Refusals name the rule and mutate
    nothing, except that a capacity refusal records the
    tenant's wait, because the wait is the fact the starvation
    bound exists to measure.
    """

    def __init__(self, policy: PrefixCachePolicy):
        if not isinstance(policy, PrefixCachePolicy):
            raise ValueError("policy must be a PrefixCachePolicy")
        self.policy = policy
        self._entries = {}
        self._evicted_ids = set()
        self._credit = {}
        self._saved = {}
        self._waiting = {}
        self._evictions = 0
        self._evicted_blocks = 0
        self._reuse_hits = 0
        self._last_step = None

    @property
    def resident_blocks(self) -> int:
        return sum(e.blocks for e in self._entries.values())

    @property
    def free_blocks(self) -> int:
        return self.policy.capacity_blocks - self.resident_blocks

    @property
    def pinned_blocks(self) -> int:
        return sum(e.blocks for e in self._entries.values()
                   if e.pinned)

    @property
    def evictions(self) -> int:
        return self._evictions

    @property
    def evicted_blocks(self) -> int:
        return self._evicted_blocks

    @property
    def reuse_hits(self) -> int:
        return self._reuse_hits

    @property
    def credit_tokens(self) -> int:
        return sum(self._credit.values())

    def tenant_blocks(self, tenant: str) -> int:
        return sum(e.blocks for e in self._entries.values()
                   if e.tenant == tenant)

    def tenant_residency(self) -> dict:
        out = {}
        for entry in self._entries.values():
            out[entry.tenant] = out.get(entry.tenant, 0) \
                + entry.blocks
        return out

    def credit_of(self, tenant: str) -> int:
        return self._credit.get(tenant, 0)

    def saved_of(self, tenant: str) -> int:
        return self._saved.get(tenant, 0)

    def waiting(self) -> dict:
        return {tenant: dict(wait)
                for tenant, wait in self._waiting.items()}

    def get(self, prefix_id: str) -> Optional[CachePrefix]:
        entry = self._entries.get(prefix_id)
        return entry.snapshot() if entry is not None else None

    def snapshot(self) -> dict:
        return {
            "capacity_blocks": self.policy.capacity_blocks,
            "resident_blocks": self.resident_blocks,
            "free_blocks": self.free_blocks,
            "pinned_blocks": self.pinned_blocks,
            "tenant_blocks": self.tenant_residency(),
            "tenant_credit": dict(self._credit),
            "tenant_saved_tokens": dict(self._saved),
            "waiting": self.waiting(),
            "prefixes": [e.snapshot().to_dict() for e in sorted(
                self._entries.values(),
                key=lambda e: e.prefix_id)],
        }

    def _decision(self, allowed, kind, message, tenant=None,
                  prefix_id=None, blocks=0, evicted=(),
                  credit_tokens=0):
        return PrefixCacheDecision(
            allowed, kind, message, tenant=tenant,
            prefix_id=prefix_id, blocks=blocks,
            resident_blocks=self.resident_blocks,
            free_blocks=self.free_blocks,
            tenant_blocks=self.tenant_blocks(tenant)
            if _is_name(tenant) else 0,
            evicted=tuple(evicted), credit_tokens=credit_tokens,
            waiting_tenants=tuple(sorted(self._waiting)))

    def _clock(self, step, tenant=None, prefix_id=None):
        if not _is_int(step) or step < 0:
            return self._decision(
                False, "invalid_request",
                "step must be an integer >= 0",
                tenant=tenant, prefix_id=prefix_id)
        if self._last_step is not None and step < self._last_step:
            return self._decision(
                False, "step_regression",
                "step %d moves backwards from step %d; the "
                "cache clock only moves forward"
                % (step, self._last_step),
                tenant=tenant, prefix_id=prefix_id)
        self._last_step = step
        return None

    def _evictable(self, entry, admitting_tenant, residency):
        if entry.pinned or entry.in_flight > 0:
            return False
        if entry.tenant == admitting_tenant:
            return True
        return residency.get(entry.tenant, 0) - entry.blocks \
            >= self.policy.guaranteed_blocks

    def plan_eviction(self, tenant: str, blocks_needed: int) -> tuple:
        """Prefix ids a fair eviction would remove, in order.

        Pure query: nothing is evicted. The admitting tenant's
        own least recently used prefixes go first, then
        prefixes from the tenant furthest above its guaranteed
        floor. Pinned and in-flight prefixes never appear, and
        no other tenant is planned below its floor. Returns
        fewer blocks than needed when the rules protect the
        rest; the caller decides whether that is enough.
        """
        if not _is_name(tenant) or not _is_int(blocks_needed) \
                or blocks_needed < 1:
            return ()
        residency = self.tenant_residency()
        remaining = dict(self._entries)
        plan = []
        freed = 0
        while freed < blocks_needed:
            candidates = [
                e for e in remaining.values()
                if self._evictable(e, tenant, residency)]
            if not candidates:
                break

            def rank(entry):
                own = 0 if entry.tenant == tenant else 1
                surplus = residency.get(entry.tenant, 0) \
                    - self.policy.guaranteed_blocks
                return (own, -surplus, entry.last_used_step,
                        entry.prefix_id)

            chosen = min(candidates, key=rank)
            plan.append(chosen.prefix_id)
            freed += chosen.blocks
            residency[chosen.tenant] -= chosen.blocks
            del remaining[chosen.prefix_id]
        return tuple(plan)

    def _apply_eviction(self, prefix_id):
        entry = self._entries.pop(prefix_id)
        self._evicted_ids.add(prefix_id)
        self._evictions += 1
        self._evicted_blocks += entry.blocks
        return entry

    def _starvation_block(self, tenant, blocks, step):
        bound = self.policy.max_wait_steps
        if bound is None:
            return None
        for waiter, wait in sorted(self._waiting.items()):
            if waiter == tenant:
                continue
            age = step - wait["since_step"]
            if age > bound and self.free_blocks - blocks \
                    < wait["blocks"]:
                return (waiter, age, wait["blocks"])
        return None

    def admit(self, tenant: str, prefix_id: str, blocks: int,
              step: int, pinned: bool = False,
              evict: bool = False) -> PrefixCacheDecision:
        """Admit one prefix, optionally evicting fairly first."""
        refusal = self._clock(step, tenant, prefix_id)
        if refusal:
            return refusal
        if not _is_name(tenant) or not _is_name(prefix_id) \
                or not _is_int(blocks) or blocks < 1 \
                or not isinstance(pinned, bool):
            return self._decision(
                False, "invalid_request",
                "admit needs a tenant, a prefix_id, and integer "
                "blocks >= 1", tenant=tenant,
                prefix_id=prefix_id)
        existing = self._entries.get(prefix_id)
        if existing is not None:
            if existing.tenant == tenant \
                    and existing.blocks == blocks:
                existing.last_used_step = step
                if pinned and not existing.pinned:
                    return self.pin(prefix_id, step, tenant=tenant)
                return self._decision(
                    True, "already_resident",
                    "prefix %r is already resident for tenant %r; "
                    "admission is a touch, not a second copy"
                    % (prefix_id, tenant),
                    tenant=tenant, prefix_id=prefix_id,
                    blocks=blocks)
            return self._decision(
                False, "prefix_conflict",
                "prefix %r is resident for tenant %r with %d "
                "block(s); tenant %r cannot admit it as %d "
                "block(s)" % (prefix_id, existing.tenant,
                              existing.blocks, tenant, blocks),
                tenant=tenant, prefix_id=prefix_id, blocks=blocks)
        quota = self.policy.tenant_quota
        if quota is not None \
                and self.tenant_blocks(tenant) + blocks > quota:
            return self._decision(
                False, "tenant_quota_exceeded",
                "tenant %r holds %d block(s); admitting %d more "
                "breaks its quota of %d"
                % (tenant, self.tenant_blocks(tenant), blocks,
                   quota),
                tenant=tenant, prefix_id=prefix_id, blocks=blocks)
        pinned_cap = self.policy.pinned_cap
        if pinned and pinned_cap is not None \
                and self.pinned_blocks + blocks > pinned_cap:
            return self._decision(
                False, "pinned_cap_exceeded",
                "pinning %d block(s) would hold %d pinned of a "
                "cap of %d; pinned space cannot crowd out the "
                "whole cache"
                % (blocks, self.pinned_blocks + blocks,
                   pinned_cap),
                tenant=tenant, prefix_id=prefix_id, blocks=blocks)
        block = self._starvation_block(tenant, blocks, step)
        if block is not None:
            waiter, age, needed = block
            return self._decision(
                False, "starvation_bound_exceeded",
                "tenant %r has waited %d step(s) for %d block(s), "
                "past the bound of %d; tenant %r may not consume "
                "the space it needs"
                % (waiter, age, needed,
                   self.policy.max_wait_steps, tenant),
                tenant=tenant, prefix_id=prefix_id, blocks=blocks)
        evicted = ()
        if blocks > self.free_blocks:
            needed = blocks - self.free_blocks
            plan = self.plan_eviction(tenant, needed) if evict \
                else ()
            freed = sum(self._entries[p].blocks for p in plan)
            if freed < needed:
                protected = sum(
                    e.blocks for e in self._entries.values()
                    if e.pinned or e.in_flight > 0)
                if tenant not in self._waiting:
                    self._waiting[tenant] = {
                        "since_step": step, "blocks": blocks}
                return self._decision(
                    False, "capacity_exceeded",
                    "prefix %r needs %d block(s) with %d free; "
                    "%d resident block(s) are pinned or in "
                    "flight and the guaranteed floor protects "
                    "the rest, so tenant %r waits"
                    % (prefix_id, blocks, self.free_blocks,
                       protected, tenant),
                    tenant=tenant, prefix_id=prefix_id,
                    blocks=blocks)
            for victim in plan:
                self._apply_eviction(victim)
            evicted = plan
        self._entries[prefix_id] = _Entry(
            prefix_id, tenant, blocks, pinned=pinned,
            admitted_step=step, last_used_step=step)
        self._evicted_ids.discard(prefix_id)
        self._waiting.pop(tenant, None)
        return self._decision(
            True, "prefix_admitted",
            "admitted prefix %r for tenant %r, %d block(s)%s"
            % (prefix_id, tenant, blocks,
               ", evicting %s" % ", ".join(evicted)
               if evicted else ""),
            tenant=tenant, prefix_id=prefix_id, blocks=blocks,
            evicted=evicted)

    def evict(self, prefix_id: str, step: int,
              tenant: Optional[str] = None) -> PrefixCacheDecision:
        """Evict one prefix under the protection rules.

        ``tenant`` is the requesting tenant. Evicting another
        tenant below its guaranteed floor is refused; the
        owner may always remove its own prefix once it is
        unpinned and no use is in flight.
        """
        refusal = self._clock(step, tenant, prefix_id)
        if refusal:
            return refusal
        if not _is_name(prefix_id) or (
                tenant is not None and not _is_name(tenant)):
            return self._decision(
                False, "invalid_request",
                "evict needs a prefix_id and a tenant name when "
                "one is given", tenant=tenant,
                prefix_id=prefix_id)
        entry = self._entries.get(prefix_id)
        if entry is None:
            kind = "evict_evicted_prefix" \
                if prefix_id in self._evicted_ids \
                else "unknown_prefix"
            return self._decision(
                False, kind,
                "prefix %r is not resident; there is nothing "
                "to evict" % prefix_id,
                tenant=tenant, prefix_id=prefix_id)
        if entry.pinned:
            return self._decision(
                False, "evict_pinned_prefix",
                "prefix %r is pinned by tenant %r; unpin it "
                "before eviction" % (prefix_id, entry.tenant),
                tenant=tenant, prefix_id=prefix_id,
                blocks=entry.blocks)
        if entry.in_flight > 0:
            return self._decision(
                False, "evict_in_flight_prefix",
                "prefix %r has %d in-flight use(s); eviction "
                "waits for them to finish"
                % (prefix_id, entry.in_flight),
                tenant=tenant, prefix_id=prefix_id,
                blocks=entry.blocks)
        if tenant != entry.tenant and self.tenant_blocks(
                entry.tenant) - entry.blocks \
                < self.policy.guaranteed_blocks:
            return self._decision(
                False, "evict_below_guarantee",
                "evicting prefix %r drops tenant %r to %d "
                "block(s), below its guaranteed floor of %d"
                % (prefix_id, entry.tenant,
                   self.tenant_blocks(entry.tenant)
                   - entry.blocks,
                   self.policy.guaranteed_blocks),
                tenant=tenant, prefix_id=prefix_id,
                blocks=entry.blocks)
        owner = entry.tenant
        removed = self._apply_eviction(prefix_id)
        return self._decision(
            True, "prefix_evicted",
            "evicted prefix %r of tenant %r, %d block(s) freed"
            % (prefix_id, owner, removed.blocks),
            tenant=tenant if tenant is not None else owner,
            prefix_id=prefix_id, blocks=removed.blocks,
            evicted=(prefix_id,))

    def remove(self, prefix_id: str, step: int,
               tenant: Optional[str] = None) -> PrefixCacheDecision:
        """Owner removal; same protections as eviction."""
        entry = self._entries.get(prefix_id) \
            if _is_name(prefix_id) else None
        if entry is not None and tenant is not None \
                and _is_name(tenant) and tenant != entry.tenant:
            refusal = self._clock(step, tenant, prefix_id)
            if refusal:
                return refusal
            return self._decision(
                False, "tenant_mismatch",
                "prefix %r belongs to tenant %r; tenant %r "
                "cannot remove it as its own"
                % (prefix_id, entry.tenant, tenant),
                tenant=tenant, prefix_id=prefix_id,
                blocks=entry.blocks)
        return self.evict(prefix_id, step, tenant=tenant)

    def pin(self, prefix_id: str, step: int,
            tenant: Optional[str] = None) -> PrefixCacheDecision:
        return self._set_pinned(prefix_id, step, tenant, True)

    def unpin(self, prefix_id: str, step: int,
              tenant: Optional[str] = None) -> PrefixCacheDecision:
        return self._set_pinned(prefix_id, step, tenant, False)

    def _set_pinned(self, prefix_id, step, tenant, pinned):
        refusal = self._clock(step, tenant, prefix_id)
        if refusal:
            return refusal
        if not _is_name(prefix_id) or (
                tenant is not None and not _is_name(tenant)):
            return self._decision(
                False, "invalid_request",
                "pin and unpin need a prefix_id",
                tenant=tenant, prefix_id=prefix_id)
        entry = self._entries.get(prefix_id)
        if entry is None:
            return self._decision(
                False, "unknown_prefix",
                "prefix %r is not resident" % prefix_id,
                tenant=tenant, prefix_id=prefix_id)
        if tenant is not None and tenant != entry.tenant:
            return self._decision(
                False, "tenant_mismatch",
                "prefix %r belongs to tenant %r; tenant %r "
                "cannot %s it"
                % (prefix_id, entry.tenant, tenant,
                   "pin" if pinned else "unpin"),
                tenant=tenant, prefix_id=prefix_id,
                blocks=entry.blocks)
        if pinned and not entry.pinned:
            cap = self.policy.pinned_cap
            if cap is not None \
                    and self.pinned_blocks + entry.blocks > cap:
                return self._decision(
                    False, "pinned_cap_exceeded",
                    "pinning prefix %r would hold %d pinned "
                    "block(s) of a cap of %d"
                    % (prefix_id,
                       self.pinned_blocks + entry.blocks, cap),
                    tenant=tenant, prefix_id=prefix_id,
                    blocks=entry.blocks)
        entry.pinned = pinned
        entry.last_used_step = step
        return self._decision(
            True, "prefix_pinned" if pinned else "prefix_unpinned",
            "%s prefix %r of tenant %r"
            % ("pinned" if pinned else "unpinned", prefix_id,
               entry.tenant),
            tenant=tenant if tenant is not None else entry.tenant,
            prefix_id=prefix_id, blocks=entry.blocks)

    def begin_use(self, prefix_id: str, step: int,
                  tenant: Optional[str] = None
                  ) -> PrefixCacheDecision:
        return self._use(prefix_id, step, tenant, 1)

    def end_use(self, prefix_id: str, step: int,
                tenant: Optional[str] = None
                ) -> PrefixCacheDecision:
        return self._use(prefix_id, step, tenant, -1)

    def _use(self, prefix_id, step, tenant, delta):
        refusal = self._clock(step, tenant, prefix_id)
        if refusal:
            return refusal
        if not _is_name(prefix_id) or (
                tenant is not None and not _is_name(tenant)):
            return self._decision(
                False, "invalid_request",
                "use actions need a prefix_id",
                tenant=tenant, prefix_id=prefix_id)
        entry = self._entries.get(prefix_id)
        if entry is None:
            kind = "use_of_evicted_prefix" \
                if prefix_id in self._evicted_ids \
                else "unknown_prefix"
            return self._decision(
                False, kind,
                "prefix %r is not resident; no use can %s"
                % (prefix_id,
                   "begin" if delta > 0 else "end"),
                tenant=tenant, prefix_id=prefix_id)
        if delta < 0 and entry.in_flight == 0:
            return self._decision(
                False, "use_underflow",
                "prefix %r has no in-flight use to end; the "
                "reference count cannot go negative" % prefix_id,
                tenant=tenant, prefix_id=prefix_id,
                blocks=entry.blocks)
        entry.in_flight += delta
        entry.last_used_step = step
        return self._decision(
            True,
            "prefix_use_began" if delta > 0 else "prefix_use_ended",
            "prefix %r now has %d in-flight use(s)"
            % (prefix_id, entry.in_flight),
            tenant=tenant if tenant is not None else entry.tenant,
            prefix_id=prefix_id, blocks=entry.blocks)

    def reuse(self, tenant: str, prefix_id: str, step: int,
              tokens: int,
              claimed_credit: Optional[int] = None
              ) -> PrefixCacheDecision:
        """Record a prefix cache hit and settle reuse credit.

        The reusing tenant saves ``tokens`` of prefill. When
        the prefix belongs to another tenant, the owner earns
        credit for exactly those tokens; self reuse earns
        none. ``claimed_credit``, when given, must match the
        computed credit or the claim is refused whole.
        """
        refusal = self._clock(step, tenant, prefix_id)
        if refusal:
            return refusal
        if not _is_name(tenant) or not _is_name(prefix_id) \
                or not _is_int(tokens) or tokens < 1 or (
                    claimed_credit is not None
                    and (not _is_int(claimed_credit)
                         or claimed_credit < 0)):
            return self._decision(
                False, "invalid_request",
                "reuse needs a tenant, a prefix_id, and integer "
                "tokens >= 1", tenant=tenant,
                prefix_id=prefix_id)
        entry = self._entries.get(prefix_id)
        if entry is None:
            kind = "reuse_of_evicted_prefix" \
                if prefix_id in self._evicted_ids \
                else "unknown_prefix"
            return self._decision(
                False, kind,
                "tenant %r claims reuse of prefix %r, which is "
                "not resident; a miss earns no credit"
                % (tenant, prefix_id),
                tenant=tenant, prefix_id=prefix_id)
        per_block = self.policy.tokens_per_block
        if per_block is not None \
                and tokens > entry.blocks * per_block:
            return self._decision(
                False, "reuse_exceeds_prefix",
                "reuse of %d token(s) exceeds prefix %r, which "
                "holds %d block(s) at %d token(s) per block"
                % (tokens, prefix_id, entry.blocks, per_block),
                tenant=tenant, prefix_id=prefix_id,
                blocks=entry.blocks)
        credit = tokens if tenant != entry.tenant else 0
        if claimed_credit is not None and claimed_credit != credit:
            return self._decision(
                False, "reuse_credit_mismatch",
                "claimed credit %d does not match computed "
                "credit %d for reuse of prefix %r by tenant %r"
                % (claimed_credit, credit, prefix_id, tenant),
                tenant=tenant, prefix_id=prefix_id,
                blocks=entry.blocks)
        entry.hits += 1
        entry.last_used_step = step
        self._reuse_hits += 1
        self._saved[tenant] = self._saved.get(tenant, 0) + tokens
        if credit:
            self._credit[entry.tenant] = \
                self._credit.get(entry.tenant, 0) + credit
        return self._decision(
            True, "prefix_reused",
            "tenant %r reused prefix %r of tenant %r, saving "
            "%d token(s), credit %d"
            % (tenant, prefix_id, entry.tenant, tokens, credit),
            tenant=tenant, prefix_id=prefix_id,
            blocks=entry.blocks, credit_tokens=credit)

    def cancel_wait(self, tenant: str, step: int
                    ) -> PrefixCacheDecision:
        refusal = self._clock(step, tenant)
        if refusal:
            return refusal
        if not _is_name(tenant):
            return self._decision(
                False, "invalid_request",
                "cancel_wait needs a tenant", tenant=tenant)
        waited = self._waiting.pop(tenant, None)
        if waited is None:
            return self._decision(
                True, "no_wait_to_cancel",
                "tenant %r was not waiting" % tenant,
                tenant=tenant)
        return self._decision(
            True, "wait_cancelled",
            "tenant %r cancelled its wait from step %d"
            % (tenant, waited["since_step"]), tenant=tenant)


def _action_of(tool, args):
    action = args.get("action")
    if action in ACTIONS:
        return action
    return _TOOL_ACTIONS.get(tool)


def check_prefix_cache(source: Any, policy: PrefixCachePolicy,
                       include_statuses: Optional[Iterable[str]]
                       = None) -> PrefixCacheReport:
    """Grade recorded prefix cache actions against one policy.

    ``source`` is a run, a trace dict, or a record list. A
    record is graded when its tool names a cache action or
    ``args`` carries a matching ``action``; arguments may be
    nested under ``args["prefix_cache"]`` or flat. Records
    count when their status is accepted or repaired, or when
    they carry no status. A recorded action the ledger refuses
    is a finding, because the trace claims it stood.
    """
    statuses = tuple(include_statuses) \
        if include_statuses is not None else DEFAULT_STATUSES
    ledger = PrefixCacheLedger(policy)
    findings = []
    actions = admitted = 0

    def finding(kind, message, step, tenant, prefix_id, tool,
                severity="error"):
        findings.append(PrefixCacheFinding(
            kind, "step %d: %s" % (step, message),
            step_index=step,
            tenant=tenant if _is_name(tenant) else None,
            prefix_id=prefix_id if _is_name(prefix_id) else None,
            tool=tool, severity=severity))

    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        nested = args.get("prefix_cache")
        if isinstance(nested, dict):
            merged = dict(args)
            merged.update(nested)
            args = merged
        status = _field(record, "status")
        if status is not None and status not in statuses:
            continue
        action = _action_of(tool, args)
        if action is None:
            continue
        index = _field(record, "index")
        step = index if _is_int(index) else position
        actions += 1
        tenant = args.get("tenant")
        prefix_id = args.get("prefix_id", args.get("id"))

        def invalid(reason):
            finding("invalid_prefix_cache_record",
                    "%s record is unusable: %s" % (action, reason),
                    step, tenant, prefix_id, tool)

        if action == "admit":
            blocks = args.get("blocks")
            pinned = args.get("pinned", False)
            evict = args.get("evict", False)
            if not _is_name(tenant) or not _is_name(prefix_id) \
                    or not _is_int(blocks) or blocks < 1 \
                    or not isinstance(pinned, bool) \
                    or not isinstance(evict, bool):
                invalid("admit needs a tenant, a prefix_id, "
                        "and integer blocks >= 1")
                continue
            decision = ledger.admit(
                tenant, prefix_id, blocks, step, pinned=pinned,
                evict=evict)
        elif action in ("evict", "remove", "pin", "unpin",
                        "begin_use", "end_use"):
            if not _is_name(prefix_id) or (
                    tenant is not None and not _is_name(tenant)):
                invalid("%s needs a prefix_id" % action)
                continue
            method = {"evict": ledger.evict,
                      "remove": ledger.remove,
                      "pin": ledger.pin,
                      "unpin": ledger.unpin,
                      "begin_use": ledger.begin_use,
                      "end_use": ledger.end_use}[action]
            decision = method(prefix_id, step, tenant=tenant)
        elif action == "reuse":
            tokens = args.get("tokens",
                              args.get("reused_tokens"))
            claimed = args.get("claimed_credit",
                               args.get("credit_tokens"))
            if not _is_name(tenant) or not _is_name(prefix_id) \
                    or not _is_int(tokens) or tokens < 1 or (
                        claimed is not None
                        and (not _is_int(claimed) or claimed < 0)):
                invalid("reuse needs a tenant, a prefix_id, "
                        "and integer tokens >= 1")
                continue
            decision = ledger.reuse(
                tenant, prefix_id, step, tokens,
                claimed_credit=claimed)
        else:  # cancel_wait
            if not _is_name(tenant):
                invalid("cancel_wait needs a tenant")
                continue
            decision = ledger.cancel_wait(tenant, step)

        if decision.allowed:
            if decision.kind == "prefix_admitted":
                admitted += 1
            if decision.kind in ("already_resident",
                                 "no_wait_to_cancel"):
                finding(decision.kind, decision.message, step,
                        tenant, prefix_id, tool, severity="info")
            continue
        kind = decision.kind
        if kind == "invalid_request":
            kind = "invalid_prefix_cache_record"
        finding(kind, decision.message, step,
                decision.tenant or tenant,
                decision.prefix_id or prefix_id, tool)

    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    return PrefixCacheReport(
        verdict, tuple(findings), actions, admitted,
        ledger.evictions, ledger.evicted_blocks,
        ledger.reuse_hits, ledger.credit_tokens,
        policy.capacity_blocks, ledger.resident_blocks,
        ledger.free_blocks, ledger.tenant_residency(),
        dict(ledger._credit), dict(ledger._saved),
        tuple(sorted(ledger.waiting())))


def prefix_cache_contract(policy: PrefixCachePolicy,
                          name: str = "prefix-cache-fairness"
                          ) -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Grades every recorded cache action so far: no tenant past
    its quota, no pinned or in-flight prefix evicted, no
    tenant evicted below its floor, no reuse credit claimed
    that the books do not support. When the serving layer
    evicts by itself, gate with ``PrefixCacheLedger`` before
    dispatch instead, since the trajectory form can only
    grade an eviction that already ran.
    """
    def predicate(records):
        report = check_prefix_cache(records, policy)
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="a prefix cache action broke the fairness rules")


def seeded_prefix_cache_cases() -> list:
    """Labelled synthetic cases: planted breaks and clean misses."""
    policy = PrefixCachePolicy(
        capacity_blocks=100, tenant_quota_blocks=60,
        guaranteed_blocks=20, max_pinned_share=0.3,
        max_wait_steps=2, tokens_per_block=16)

    def rec(index, tool, **args):
        return {"index": index, "tool": tool, "args": args,
                "status": "accepted"}

    def case(name, planted, records, case_policy=None):
        return {"name": name, "planted": planted,
                "records": records,
                "policy": policy if case_policy is None
                else case_policy}

    cases = [
        case("tenant-over-quota", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=70)]),
        case("capacity-without-eviction", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=60),
            rec(1, "admit_prefix", tenant="b", prefix_id="p2",
                blocks=50)]),
        case("evict-pinned", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="sys",
                blocks=20, pinned=True),
            rec(1, "evict_prefix", tenant="b", prefix_id="sys")]),
        case("evict-in-flight", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "begin_prefix_use", tenant="a",
                prefix_id="p1"),
            rec(2, "evict_prefix", tenant="b", prefix_id="p1")]),
        case("evict-below-guarantee", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "admit_prefix", tenant="b", prefix_id="p2",
                blocks=20),
            rec(2, "evict_prefix", tenant="b", prefix_id="p1")]),
        case("pinned-land-grab", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=40, pinned=True)]),
        case("reuse-of-evicted", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "evict_prefix", tenant="a", prefix_id="p1"),
            rec(2, "reuse_prefix", tenant="b", prefix_id="p1",
                tokens=100)]),
        case("self-credit-farming", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "reuse_prefix", tenant="a", prefix_id="p1",
                tokens=100, claimed_credit=100)]),
        case("credit-overclaim", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "reuse_prefix", tenant="b", prefix_id="p1",
                tokens=100, claimed_credit=200)]),
        case("reuse-exceeds-prefix", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=2),
            rec(1, "reuse_prefix", tenant="b", prefix_id="p1",
                tokens=100)]),
        case("starvation-bound", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=60),
            rec(1, "admit_prefix", tenant="b", prefix_id="p2",
                blocks=50),
            rec(2, "admit_prefix", tenant="c", prefix_id="p3",
                blocks=20),
            rec(5, "admit_prefix", tenant="d", prefix_id="p4",
                blocks=20)]),
        case("pin-other-tenant", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "pin_prefix", tenant="b", prefix_id="p1")]),
        case("prefix-conflict", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "admit_prefix", tenant="b", prefix_id="p1",
                blocks=10)]),
        case("use-underflow", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "end_prefix_use", tenant="a",
                prefix_id="p1")]),
        case("share-quota", True, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=60)],
            case_policy=PrefixCachePolicy(
                capacity_blocks=100, max_tenant_share=0.5)),
        case("quota-met-exactly", False, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=60),
            rec(1, "admit_prefix", tenant="b", prefix_id="p2",
                blocks=40)]),
        case("evict-own-then-admit", False, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=60),
            rec(1, "evict_prefix", tenant="a", prefix_id="p1"),
            rec(2, "admit_prefix", tenant="b", prefix_id="p2",
                blocks=50)]),
        case("unpin-then-evict", False, [
            rec(0, "admit_prefix", tenant="a", prefix_id="sys",
                blocks=20, pinned=True),
            rec(1, "unpin_prefix", tenant="a", prefix_id="sys"),
            rec(2, "evict_prefix", tenant="a", prefix_id="sys")]),
        case("use-ends-then-evict", False, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "begin_prefix_use", tenant="b",
                prefix_id="p1"),
            rec(2, "end_prefix_use", tenant="b",
                prefix_id="p1"),
            rec(3, "evict_prefix", tenant="a", prefix_id="p1")]),
        case("cross-tenant-credit-exact", False, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "reuse_prefix", tenant="b", prefix_id="p1",
                tokens=320, claimed_credit=320)]),
        case("self-reuse-no-credit", False, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "reuse_prefix", tenant="a", prefix_id="p1",
                tokens=320, claimed_credit=0)]),
        case("evict-down-to-floor", False, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "admit_prefix", tenant="a", prefix_id="p2",
                blocks=20),
            rec(2, "evict_prefix", tenant="b", prefix_id="p2")]),
        case("fair-eviction-admit", False, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=20),
            rec(1, "admit_prefix", tenant="a", prefix_id="p2",
                blocks=20),
            rec(2, "admit_prefix", tenant="b", prefix_id="p3",
                blocks=40),
            rec(3, "admit_prefix", tenant="c", prefix_id="p4",
                blocks=40, evict=True)]),
        case("pinned-cap-met-exactly", False, [
            rec(0, "admit_prefix", tenant="a", prefix_id="sys",
                blocks=30, pinned=True),
            rec(1, "admit_prefix", tenant="b", prefix_id="p2",
                blocks=40)]),
        case("waiter-admitted-after-eviction", False, [
            rec(0, "admit_prefix", tenant="a", prefix_id="p1",
                blocks=60),
            rec(1, "evict_prefix", tenant="a", prefix_id="p1"),
            rec(2, "admit_prefix", tenant="b", prefix_id="p2",
                blocks=50)]),
    ]
    return cases


def evaluate_prefix_cache(cases: Optional[list] = None) -> dict:
    cases = seeded_prefix_cache_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_prefix_cache(entry["records"],
                                    entry["policy"])
        if entry["planted"]:
            if report.ok:
                missed += 1
            else:
                caught += 1
        else:
            clean += 1
            if not report.ok:
                false_positives += 1
    return {"caught": caught, "missed": missed,
            "false_positives": false_positives, "clean": clean}
