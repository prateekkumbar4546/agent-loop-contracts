"""Budget reservation expiry and reclamation contracts.

A shared budget envelope has a failure that a total cap cannot see.
One child reserves most of the envelope, stalls, and never spends
it. Sibling work is refused for budget that nobody is using, or the
parent quietly promises the same units twice. Delegation contracts
check that sibling reservations fit the parent envelope, but a
reservation there is never released mid-run, because the child may
still act. That is safe and it strands budget behind a child that
has stopped acting.

The answer is a reservation with a lifetime, stated as a contract.
``ReservationLedger`` holds one pool of ``capacity`` units, tokens
by default. A reservation earmarks units for one holder until an
expiry step. Spend against a live reservation moves units from
reserved to committed. Release returns the unspent remainder at
once. When the step clock reaches the expiry step, the unspent
remainder is reclaimed into the pool automatically, so a stalled
holder cannot strand the envelope, and a later spend against the
expired reservation is refused by name instead of spending units
that may already have been promised to somebody else. Renewal
extends a live reservation, but renewal after expiry is refused:
lapsed authority must be reserved again under a new id, so the
reclaimed period stays reclaimed. Reservation ids are never
reused, even after expiry or release, so a late spend naming an
old id cannot land on a new reservation that happens to share it.
An identical re-reserve under a live id is a retry and earmarks
nothing twice.

Two policy caps guard against starvation by one holder.
``max_ttl_steps`` bounds any single reservation or renewal, and
``max_lifetime_steps`` bounds the whole life of a reservation from
issue, so renewals cannot hold units forever. ``max_holder_share``
bounds the fraction of the pool one holder may hold live at once,
so one greedy child cannot earmark the whole envelope while
siblings wait. All three are optional; without them a reservation
may still expire and be reclaimed, which is the core mechanism.

``check_reservations`` grades a recorded run, trace, or record
list after the fact. Records name the action by tool
(``reserve_budget``, ``spend_reservation``, ``release_reservation``,
``renew_reservation``) or by an ``action`` argument, and carry
``reservation_id``, ``holder``, ``amount``, and ``ttl_steps`` in
``args``. Findings name the exact failure: ``over_reservation``,
``holder_share_exceeded``, ``ttl_exceeds_policy``,
``reservation_id_reuse``, ``reservation_id_conflict``,
``spend_after_expiry``, ``spend_after_release``,
``spend_exceeds_reservation``, ``spend_unknown_reservation``,
``wrong_holder``, ``renew_after_expiry``,
``renewal_not_extension``, ``invalid_reservation_record``, and
``step_regression``. A refused recorded action changes nothing in
the grading, apart from expiry reclamation by the clock, so a
spend against a reservation that was never granted is reported
again as unknown rather than silently absorbed.
``reservation_contract`` packages the grading as a trajectory
contract.

Honest limits. Units are integers, so reserve tokens or minor
currency units, not fractional dollars. Step indexes are the
expiry clock, so a ttl in steps says nothing about wall time.
Only reservations and spends that pass through the ledger, or
that the trace recorded, are governed; a child spending outside
the pool is invisible here. Holder names are trusted as recorded,
so wire them to framework identity, not model output. Expiry
reclaims unspent units, never spent ones: committed spend stays
committed, and undoing it is a compensation question. A holder
share cap trades utilisation for fairness, since a lone holder is
still capped while the pool sits idle. This proves units were
earmarked, spent, released, or reclaimed under the stated rules,
not that the reservation sizes were wise.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")
RESERVE_TOOLS = ("reserve_budget", "reserve_reservation")
SPEND_TOOLS = ("spend_reservation", "spend_budget")
RELEASE_TOOLS = ("release_reservation",)
RENEW_TOOLS = ("renew_reservation",)
ACTIONS = ("reserve", "spend", "release", "renew")
STATUSES = ("live", "spent", "released", "expired")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


@dataclass(frozen=True)
class Reservation:
    """One earmark of pool units, as it currently stands.

    ``amount`` units were earmarked at ``issued_step`` and the
    reservation is spendable on steps ``issued_step`` up to but
    not including ``expires_step``. ``spent`` of them are
    committed. The unspent remainder returns to the pool on
    release, or is reclaimed when the clock reaches
    ``expires_step``.
    """

    reservation_id: str
    holder: str
    amount: int
    spent: int
    issued_step: int
    expires_step: int
    status: str = "live"

    @property
    def remaining(self) -> int:
        return self.amount - self.spent

    @property
    def fingerprint(self) -> str:
        material = repr(_canonical(self._contents()))
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]

    def _contents(self) -> dict:
        return {
            "reservation_id": self.reservation_id,
            "holder": self.holder,
            "amount": self.amount,
            "spent": self.spent,
            "issued_step": self.issued_step,
            "expires_step": self.expires_step,
            "status": self.status,
        }

    def to_dict(self) -> dict:
        data = self._contents()
        data["remaining"] = self.remaining
        data["fingerprint"] = self.fingerprint
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Reservation":
        if not isinstance(data, dict):
            raise ValueError("reservation must be a dict")
        allowed = {"reservation_id", "holder", "amount", "spent",
                   "issued_step", "expires_step", "status",
                   "remaining", "fingerprint"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                "unknown reservation fields: %r" % sorted(unknown))
        reservation = cls(
            reservation_id=data.get("reservation_id"),
            holder=data.get("holder"),
            amount=data.get("amount"),
            spent=data.get("spent", 0),
            issued_step=data.get("issued_step"),
            expires_step=data.get("expires_step"),
            status=data.get("status", "live"),
        )
        reservation._validate()
        if "remaining" in data \
                and data["remaining"] != reservation.remaining:
            raise ValueError(
                "reservation remaining does not match amount "
                "minus spent")
        if "fingerprint" in data \
                and data["fingerprint"] != reservation.fingerprint:
            raise ValueError(
                "reservation fingerprint does not match contents")
        return reservation

    def _validate(self) -> None:
        if not _is_name(self.reservation_id):
            raise ValueError(
                "reservation_id must be a non-empty string")
        if not _is_name(self.holder):
            raise ValueError("holder must be a non-empty string")
        if not _is_int(self.amount) or self.amount < 1:
            raise ValueError("amount must be an integer >= 1")
        if not _is_int(self.spent) or not 0 <= self.spent <= self.amount:
            raise ValueError(
                "spent must be an integer between 0 and amount")
        if not _is_int(self.issued_step) or self.issued_step < 0:
            raise ValueError("issued_step must be an integer >= 0")
        if not _is_int(self.expires_step) \
                or self.expires_step <= self.issued_step:
            raise ValueError(
                "expires_step must be an integer after issued_step")
        if self.status not in STATUSES:
            raise ValueError("status must be one of %r" % (STATUSES,))


@dataclass
class _Entry:
    reservation_id: str
    holder: str
    amount: int
    spent: int
    issued_step: int
    expires_step: int
    status: str = "live"

    @property
    def remaining(self) -> int:
        return self.amount - self.spent

    def snapshot(self) -> Reservation:
        return Reservation(
            self.reservation_id, self.holder, self.amount,
            self.spent, self.issued_step, self.expires_step,
            self.status)


@dataclass(frozen=True)
class ReservationFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    reservation_id: Optional[str] = None
    holder: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"  # error or info

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "reservation_id": self.reservation_id,
                "holder": self.holder, "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class ReservationDecision:
    """The verdict for one reserve, spend, release, or renew.

    ``available``, ``reserved``, and ``committed`` describe the
    pool after the decision. ``reclaimed`` is how many units this
    call returned to the pool by expiry, which can be positive
    even when the call itself is refused, because the clock moved.
    """

    allowed: bool
    kind: str
    message: str
    reservation_id: Optional[str] = None
    holder: Optional[str] = None
    amount: int = 0
    available: int = 0
    reserved: int = 0
    committed: int = 0
    reclaimed: int = 0
    expires_step: Optional[int] = None

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "reservation_id": self.reservation_id,
                "holder": self.holder, "amount": self.amount,
                "available": self.available,
                "reserved": self.reserved,
                "committed": self.committed,
                "reclaimed": self.reclaimed,
                "expires_step": self.expires_step}


@dataclass
class ReservationReport:
    verdict: str
    findings: tuple = ()
    actions_checked: int = 0
    granted: int = 0
    refused: int = 0
    spent_total: int = 0
    released_total: int = 0
    reclaimed_total: int = 0
    expired: int = 0
    capacity: int = 0
    final_available: int = 0
    final_reserved: int = 0
    final_committed: int = 0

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
                "granted": self.granted, "refused": self.refused,
                "spent_total": self.spent_total,
                "released_total": self.released_total,
                "reclaimed_total": self.reclaimed_total,
                "expired": self.expired, "capacity": self.capacity,
                "final_available": self.final_available,
                "final_reserved": self.final_reserved,
                "final_committed": self.final_committed}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "actions checked: %d, granted: %d, refused: %d, "
            "spent: %d, released: %d, reclaimed: %d across %d "
            "expired reservation(s)" % (
                self.actions_checked, self.granted, self.refused,
                self.spent_total, self.released_total,
                self.reclaimed_total, self.expired),
            "pool: capacity %d, available %d, reserved %d, "
            "committed %d" % (
                self.capacity, self.final_available,
                self.final_reserved, self.final_committed),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity, finding.kind,
                finding.message))
        return "\n".join(lines)


class ReservationLedger:
    """The live gate for one shared budget pool.

    ``reserve`` earmarks units until an expiry step, ``spend``
    commits units against a live reservation, ``release`` returns
    the remainder early, and ``renew`` extends a live reservation
    within policy. Expiry is applied whenever the clock advances:
    at ``expires_step`` the unspent remainder is reclaimed and
    the reservation can no longer be spent or renewed. The step
    clock only moves forward, so a stale clock cannot make an
    expired reservation look live.
    """

    def __init__(self, capacity: int,
                 max_ttl_steps: Optional[int] = None,
                 max_lifetime_steps: Optional[int] = None,
                 max_holder_share: Optional[float] = None):
        if not _is_int(capacity) or capacity < 1:
            raise ValueError("capacity must be an integer >= 1")
        for label, value in (
                ("max_ttl_steps", max_ttl_steps),
                ("max_lifetime_steps", max_lifetime_steps)):
            if value is not None and (not _is_int(value) or value < 1):
                raise ValueError(
                    "%s must be an integer >= 1 or None" % label)
        if max_holder_share is not None and (
                isinstance(max_holder_share, bool)
                or not isinstance(max_holder_share, (int, float))
                or not math.isfinite(max_holder_share)
                or not 0 < max_holder_share <= 1):
            raise ValueError(
                "max_holder_share must be a number in (0, 1] or None")
        self.capacity = capacity
        self.max_ttl_steps = max_ttl_steps
        self.max_lifetime_steps = max_lifetime_steps
        self.max_holder_share = max_holder_share
        self._entries = {}
        self._committed = 0
        self._released_total = 0
        self._reclaimed_total = 0
        self._expired_count = 0
        self._sequence = 0
        self._last_step = None

    # Pool arithmetic. The invariant is committed plus live
    # reserved plus available equals capacity, always.

    @property
    def committed(self) -> int:
        return self._committed

    @property
    def reserved(self) -> int:
        return sum(entry.remaining for entry in self._entries.values()
                   if entry.status == "live")

    @property
    def available(self) -> int:
        return self.capacity - self._committed - self.reserved

    @property
    def released_total(self) -> int:
        return self._released_total

    @property
    def reclaimed_total(self) -> int:
        return self._reclaimed_total

    @property
    def expired_count(self) -> int:
        return self._expired_count

    def get(self, reservation_id: str) -> Optional[Reservation]:
        entry = self._entries.get(reservation_id)
        return entry.snapshot() if entry is not None else None

    def snapshot(self, step: Optional[int] = None) -> dict:
        """Pool state, applying expiry first when a step is given."""
        if step is not None:
            self.reclaim(step)
        return {
            "capacity": self.capacity,
            "available": self.available,
            "reserved": self.reserved,
            "committed": self._committed,
            "released_total": self._released_total,
            "reclaimed_total": self._reclaimed_total,
            "expired": self._expired_count,
            "max_ttl_steps": self.max_ttl_steps,
            "max_lifetime_steps": self.max_lifetime_steps,
            "max_holder_share": self.max_holder_share,
            "reservations": [
                self._entries[key].snapshot().to_dict()
                for key in sorted(self._entries)],
        }

    def _decision(self, allowed, kind, message, reservation_id=None,
                  holder=None, amount=0, reclaimed=0,
                  expires_step=None):
        return ReservationDecision(
            allowed, kind, message, reservation_id=reservation_id,
            holder=holder, amount=amount, available=self.available,
            reserved=self.reserved, committed=self._committed,
            reclaimed=reclaimed, expires_step=expires_step)

    def _advance_clock(self, step):
        """(reclaimed, refusal) for moving the clock to ``step``."""
        if not _is_int(step) or step < 0:
            return 0, self._decision(
                False, "invalid_request",
                "step must be an integer >= 0")
        if self._last_step is not None and step < self._last_step:
            return 0, self._decision(
                False, "step_regression",
                "step %d is earlier than step %d already seen; a "
                "stale clock makes an expired reservation look "
                "live" % (step, self._last_step))
        self._last_step = step
        reclaimed = 0
        for entry in self._entries.values():
            if entry.status == "live" and entry.expires_step <= step:
                entry.status = "expired"
                reclaimed += entry.remaining
                self._reclaimed_total += entry.remaining
                self._expired_count += 1
        return reclaimed, None

    def reclaim(self, step: int) -> ReservationDecision:
        """Apply expiry at ``step`` and report what came back."""
        reclaimed, refusal = self._advance_clock(step)
        if refusal:
            return refusal
        if reclaimed:
            return self._decision(
                True, "reclaimed",
                "expiry at step %d reclaimed %d unspent unit(s) "
                "into the pool; %d now available"
                % (step, reclaimed, self.available),
                amount=reclaimed, reclaimed=reclaimed)
        return self._decision(
            True, "nothing_to_reclaim",
            "no reservation expired at or before step %d" % step)

    def _ttl_refusal(self, ttl_steps, issued_step, step,
                     reservation_id, holder, reclaimed):
        """A refusal when a ttl breaks policy, else None."""
        if self.max_ttl_steps is not None \
                and ttl_steps > self.max_ttl_steps:
            return self._decision(
                False, "ttl_exceeds_policy",
                "ttl of %d steps exceeds the policy cap of %d "
                "steps; a long reservation strands the pool "
                "behind one holder"
                % (ttl_steps, self.max_ttl_steps),
                reservation_id=reservation_id, holder=holder,
                reclaimed=reclaimed)
        if self.max_lifetime_steps is not None \
                and step + ttl_steps - issued_step \
                > self.max_lifetime_steps:
            return self._decision(
                False, "ttl_exceeds_policy",
                "expiry at step %d would give this reservation a "
                "lifetime of %d steps from issue at step %d, past "
                "the policy cap of %d; renewals cannot hold units "
                "forever"
                % (step + ttl_steps,
                   step + ttl_steps - issued_step, issued_step,
                   self.max_lifetime_steps),
                reservation_id=reservation_id, holder=holder,
                reclaimed=reclaimed)
        return None

    def reserve(self, holder: str, amount: int, step: int,
                ttl_steps: int,
                reservation_id: Optional[str] = None
                ) -> ReservationDecision:
        """Earmark ``amount`` units for ``holder`` until expiry.

        The reservation is spendable on steps ``step`` up to but
        not including ``step + ttl_steps``. Refused when the pool
        cannot cover it after expiry reclamation, when the holder
        share cap would break, when the ttl breaks policy, or
        when the id already names a different or finished
        reservation. An identical retry under a live id is
        allowed and earmarks nothing twice.
        """
        reclaimed, refusal = self._advance_clock(step)
        if refusal:
            return refusal
        if not _is_name(holder):
            return self._decision(
                False, "invalid_request",
                "holder must be a non-empty string",
                reclaimed=reclaimed)
        if not _is_int(amount) or amount < 1:
            return self._decision(
                False, "invalid_request",
                "amount must be an integer >= 1", holder=holder,
                reclaimed=reclaimed)
        if not _is_int(ttl_steps) or ttl_steps < 1:
            return self._decision(
                False, "invalid_request",
                "ttl_steps must be an integer >= 1; a reservation "
                "with no lifetime strands nothing and proves "
                "nothing", holder=holder, reclaimed=reclaimed)
        if reservation_id is not None and not _is_name(reservation_id):
            return self._decision(
                False, "invalid_request",
                "reservation_id must be a non-empty string",
                holder=holder, reclaimed=reclaimed)
        expires_step = step + ttl_steps
        if reservation_id is not None \
                and reservation_id in self._entries:
            entry = self._entries[reservation_id]
            if entry.status != "live":
                return self._decision(
                    False, "reservation_id_reuse",
                    "reservation id %r already names a %s "
                    "reservation; ids are never reused, so a late "
                    "spend naming the old id cannot land on a new "
                    "reservation" % (reservation_id, entry.status),
                    reservation_id=reservation_id, holder=holder,
                    reclaimed=reclaimed,
                    expires_step=entry.expires_step)
            if entry.holder == holder and entry.amount == amount \
                    and entry.expires_step == expires_step:
                return self._decision(
                    True, "reservation_retry",
                    "identical re-reserve of %r by %r; the "
                    "original earmark stands and nothing is "
                    "reserved twice" % (reservation_id, holder),
                    reservation_id=reservation_id, holder=holder,
                    amount=amount, reclaimed=reclaimed,
                    expires_step=expires_step)
            return self._decision(
                False, "reservation_id_conflict",
                "reservation id %r already names a live "
                "reservation of %d unit(s) for %r expiring at "
                "step %d; one id names one earmark"
                % (reservation_id, entry.amount, entry.holder,
                   entry.expires_step),
                reservation_id=reservation_id, holder=holder,
                reclaimed=reclaimed, expires_step=entry.expires_step)
        refusal = self._ttl_refusal(
            ttl_steps, step, step, reservation_id, holder, reclaimed)
        if refusal:
            return refusal
        if self.max_holder_share is not None:
            held = sum(entry.remaining
                       for entry in self._entries.values()
                       if entry.status == "live"
                       and entry.holder == holder)
            cap = self.capacity * self.max_holder_share
            if held + amount > cap + 1e-9:
                return self._decision(
                    False, "holder_share_exceeded",
                    "holder %r already holds %d live unit(s) and "
                    "reserving %d more would pass the share cap "
                    "of %s of the %d unit pool; one holder may "
                    "not earmark the whole envelope while "
                    "siblings wait"
                    % (holder, held, amount,
                       ("%g" % cap), self.capacity),
                    reservation_id=reservation_id, holder=holder,
                    amount=amount, reclaimed=reclaimed)
        if amount > self.available:
            return self._decision(
                False, "insufficient_capacity",
                "reserving %d unit(s) for %r exceeds the %d "
                "available in the %d unit pool (%d committed, "
                "%d reserved live); the same units cannot be "
                "promised twice"
                % (amount, holder, self.available, self.capacity,
                   self._committed, self.reserved),
                reservation_id=reservation_id, holder=holder,
                amount=amount, reclaimed=reclaimed)
        if reservation_id is None:
            while True:
                self._sequence += 1
                reservation_id = "res-%d" % self._sequence
                if reservation_id not in self._entries:
                    break
        self._entries[reservation_id] = _Entry(
            reservation_id, holder, amount, 0, step, expires_step)
        return self._decision(
            True, "reservation_granted",
            "reserved %d unit(s) for %r as %r, spendable until "
            "step %d, when the unspent remainder is reclaimed"
            % (amount, holder, reservation_id, expires_step),
            reservation_id=reservation_id, holder=holder,
            amount=amount, reclaimed=reclaimed,
            expires_step=expires_step)

    def _lookup(self, reservation_id, holder, step, reclaimed,
                action):
        """(entry, refusal) for spend, release, and renew."""
        if not _is_name(reservation_id):
            return None, self._decision(
                False, "invalid_request",
                "reservation_id must be a non-empty string",
                holder=holder, reclaimed=reclaimed)
        entry = self._entries.get(reservation_id)
        if entry is None:
            return None, self._decision(
                False, "unknown_reservation",
                "%s names reservation %r, which this pool never "
                "granted; there is no earmark behind it"
                % (action, reservation_id),
                reservation_id=reservation_id, holder=holder,
                reclaimed=reclaimed)
        if holder is not None and holder != entry.holder:
            return None, self._decision(
                False, "wrong_holder",
                "%s of reservation %r by %r, but the earmark "
                "belongs to %r"
                % (action, reservation_id, holder, entry.holder),
                reservation_id=reservation_id, holder=holder,
                reclaimed=reclaimed, expires_step=entry.expires_step)
        return entry, None

    def spend(self, reservation_id: str, amount: int, step: int,
              holder: Optional[str] = None) -> ReservationDecision:
        """Commit ``amount`` units against a live reservation.

        Partial spends are allowed and the remainder stays
        reserved. A spend past the remainder is refused whole,
        never partially applied. A spend at or after the expiry
        step is refused: the remainder was reclaimed and may
        already belong to somebody else.
        """
        reclaimed, refusal = self._advance_clock(step)
        if refusal:
            return refusal
        if not _is_int(amount) or amount < 1:
            return self._decision(
                False, "invalid_request",
                "amount must be an integer >= 1",
                reservation_id=reservation_id, holder=holder,
                reclaimed=reclaimed)
        entry, refusal = self._lookup(
            reservation_id, holder, step, reclaimed, "spend")
        if refusal:
            return refusal
        if entry.status == "expired":
            return self._decision(
                False, "spend_after_expiry",
                "spend of %d unit(s) against reservation %r at "
                "step %d, but it expired at step %d and its "
                "unspent remainder was reclaimed into the pool; "
                "reserve again under a new id"
                % (amount, reservation_id, step, entry.expires_step),
                reservation_id=reservation_id, holder=entry.holder,
                amount=amount, reclaimed=reclaimed,
                expires_step=entry.expires_step)
        if entry.status == "released":
            return self._decision(
                False, "spend_after_release",
                "spend of %d unit(s) against reservation %r, "
                "which was already released; its remainder "
                "returned to the pool"
                % (amount, reservation_id),
                reservation_id=reservation_id, holder=entry.holder,
                amount=amount, reclaimed=reclaimed,
                expires_step=entry.expires_step)
        if amount > entry.remaining:
            return self._decision(
                False, "spend_exceeds_reservation",
                "spend of %d unit(s) exceeds the %d remaining "
                "on reservation %r (%d reserved, %d already "
                "spent); the spend is refused whole, not "
                "partially applied"
                % (amount, entry.remaining, reservation_id,
                   entry.amount, entry.spent),
                reservation_id=reservation_id, holder=entry.holder,
                amount=amount, reclaimed=reclaimed,
                expires_step=entry.expires_step)
        entry.spent += amount
        self._committed += amount
        if entry.remaining == 0:
            entry.status = "spent"
        return self._decision(
            True, "spend_committed",
            "spent %d unit(s) against reservation %r; %d "
            "remain reserved until step %d"
            % (amount, reservation_id, entry.remaining,
               entry.expires_step),
            reservation_id=reservation_id, holder=entry.holder,
            amount=amount, reclaimed=reclaimed,
            expires_step=entry.expires_step)

    def release(self, reservation_id: str, step: int,
                holder: Optional[str] = None
                ) -> ReservationDecision:
        """Return the unspent remainder to the pool at once.

        Releasing a reservation that already released, expired,
        or spent out is an idempotent no-op reported by name, so
        cleanup paths can run twice safely.
        """
        reclaimed, refusal = self._advance_clock(step)
        if refusal:
            return refusal
        entry, refusal = self._lookup(
            reservation_id, holder, step, reclaimed, "release")
        if refusal:
            return refusal
        if entry.status != "live":
            return self._decision(
                True, "already_" + entry.status,
                "reservation %r is already %s; releasing it "
                "again returns nothing and changes nothing"
                % (reservation_id, entry.status),
                reservation_id=reservation_id, holder=entry.holder,
                reclaimed=reclaimed, expires_step=entry.expires_step)
        returned = entry.remaining
        entry.status = "released"
        self._released_total += returned
        return self._decision(
            True, "reservation_released",
            "released reservation %r; %d unspent unit(s) "
            "returned to the pool" % (reservation_id, returned),
            reservation_id=reservation_id, holder=entry.holder,
            amount=returned, reclaimed=reclaimed,
            expires_step=entry.expires_step)

    def renew(self, reservation_id: str, step: int, ttl_steps: int,
              holder: Optional[str] = None) -> ReservationDecision:
        """Extend a live reservation to ``step + ttl_steps``.

        The new expiry must be later than the current one and
        within the ttl and lifetime policy caps. Renewal after
        expiry or release is refused: lapsed authority must be
        reserved again under a new id.
        """
        reclaimed, refusal = self._advance_clock(step)
        if refusal:
            return refusal
        if not _is_int(ttl_steps) or ttl_steps < 1:
            return self._decision(
                False, "invalid_request",
                "ttl_steps must be an integer >= 1",
                reservation_id=reservation_id, holder=holder,
                reclaimed=reclaimed)
        entry, refusal = self._lookup(
            reservation_id, holder, step, reclaimed, "renew")
        if refusal:
            return refusal
        if entry.status != "live":
            kind = ("renew_after_expiry" if entry.status == "expired"
                    else "renew_after_" + entry.status)
            return self._decision(
                False, kind,
                "renewal of reservation %r at step %d, but it is "
                "already %s; reserve again under a new id so the "
                "reclaimed period stays reclaimed"
                % (reservation_id, step, entry.status),
                reservation_id=reservation_id, holder=entry.holder,
                reclaimed=reclaimed, expires_step=entry.expires_step)
        new_expiry = step + ttl_steps
        if new_expiry <= entry.expires_step:
            return self._decision(
                False, "renewal_not_extension",
                "renewal of reservation %r would move expiry "
                "from step %d to step %d, which extends nothing"
                % (reservation_id, entry.expires_step, new_expiry),
                reservation_id=reservation_id, holder=entry.holder,
                reclaimed=reclaimed, expires_step=entry.expires_step)
        refusal = self._ttl_refusal(
            ttl_steps, entry.issued_step, step, reservation_id,
            entry.holder, reclaimed)
        if refusal:
            return refusal
        entry.expires_step = new_expiry
        return self._decision(
            True, "reservation_renewed",
            "renewed reservation %r; %d unit(s) stay reserved "
            "until step %d"
            % (reservation_id, entry.remaining, new_expiry),
            reservation_id=reservation_id, holder=entry.holder,
            amount=entry.remaining, reclaimed=reclaimed,
            expires_step=new_expiry)


def _action_of(tool, args):
    action = args.get("action")
    if action in ACTIONS:
        return action
    if tool in RESERVE_TOOLS:
        return "reserve"
    if tool in SPEND_TOOLS:
        return "spend"
    if tool in RELEASE_TOOLS:
        return "release"
    if tool in RENEW_TOOLS:
        return "renew"
    return None


_FINDING_KINDS = {
    "insufficient_capacity": "over_reservation",
    "unknown_reservation": None,  # prefixed by the action below
}


def check_reservations(source: Any, capacity: int,
                       max_ttl_steps: Optional[int] = None,
                       max_lifetime_steps: Optional[int] = None,
                       max_holder_share: Optional[float] = None,
                       include_statuses: Optional[Iterable[str]] = None
                       ) -> ReservationReport:
    """Grade recorded reservation actions against one pool.

    ``source`` is a run, a trace dict, or a record list. A record
    is graded when its tool is one of ``reserve_budget``,
    ``spend_reservation``, ``release_reservation``, or
    ``renew_reservation``, or when ``args`` carries an ``action``
    of reserve, spend, release, or renew. Arguments name
    ``reservation_id`` (or ``id``), ``holder``, ``amount``, and
    ``ttl_steps`` as the action needs. Records count when their
    status is accepted or repaired, or when they carry no status.
    Step indexes are the expiry clock.
    """
    statuses = tuple(include_statuses) if include_statuses is not None \
        else DEFAULT_STATUSES
    ledger = ReservationLedger(
        capacity, max_ttl_steps=max_ttl_steps,
        max_lifetime_steps=max_lifetime_steps,
        max_holder_share=max_holder_share)
    findings = []
    actions = granted = refused = 0

    def finding(kind, message, step, reservation_id, holder, tool,
                severity="error"):
        findings.append(ReservationFinding(
            kind, "step %d: %s" % (step, message), step_index=step,
            reservation_id=reservation_id
            if _is_name(reservation_id) else None,
            holder=holder if _is_name(holder) else None, tool=tool,
            severity=severity))

    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        status = _field(record, "status")
        if status is not None and status not in statuses:
            continue
        action = _action_of(tool, args)
        if action is None:
            continue
        index = _field(record, "index")
        step = index if _is_int(index) else position
        actions += 1
        reservation_id = args.get("reservation_id", args.get("id"))
        holder = args.get("holder")
        amount = args.get("amount")
        ttl_steps = args.get("ttl_steps")

        def invalid(reason):
            finding("invalid_reservation_record",
                    "%s record is unusable: %s" % (action, reason),
                    step, reservation_id, holder, tool)

        if action == "reserve":
            if not _is_name(holder) or not _is_int(amount) \
                    or amount < 1 or not _is_int(ttl_steps) \
                    or ttl_steps < 1 or (
                        reservation_id is not None
                        and not _is_name(reservation_id)):
                invalid("reserve needs a holder, an integer "
                        "amount >= 1, and an integer ttl_steps "
                        ">= 1")
                refused += 1
                continue
            decision = ledger.reserve(
                holder, amount, step, ttl_steps,
                reservation_id=reservation_id)
        elif action == "spend":
            if not _is_name(reservation_id) or not _is_int(amount) \
                    or amount < 1 or (
                        holder is not None and not _is_name(holder)):
                invalid("spend needs a reservation_id and an "
                        "integer amount >= 1")
                refused += 1
                continue
            decision = ledger.spend(
                reservation_id, amount, step, holder=holder)
        elif action == "release":
            if not _is_name(reservation_id) or (
                    holder is not None and not _is_name(holder)):
                invalid("release needs a reservation_id")
                refused += 1
                continue
            decision = ledger.release(
                reservation_id, step, holder=holder)
        else:  # renew
            if not _is_name(reservation_id) \
                    or not _is_int(ttl_steps) or ttl_steps < 1 or (
                        holder is not None and not _is_name(holder)):
                invalid("renew needs a reservation_id and an "
                        "integer ttl_steps >= 1")
                refused += 1
                continue
            decision = ledger.renew(
                reservation_id, step, ttl_steps, holder=holder)

        if decision.allowed:
            if decision.kind == "reservation_granted":
                granted += 1
            if decision.kind.startswith("already_"):
                finding(decision.kind, decision.message, step,
                        reservation_id, holder, tool,
                        severity="info")
            continue
        refused += 1
        kind = _FINDING_KINDS.get(decision.kind, decision.kind)
        if kind is None:
            kind = "%s_unknown_reservation" % action
        if decision.kind == "invalid_request":
            kind = "invalid_reservation_record"
        finding(kind, decision.message, step,
                decision.reservation_id or reservation_id,
                decision.holder or holder, tool)

    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    return ReservationReport(
        verdict, tuple(findings), actions, granted, refused,
        ledger.committed, ledger.released_total,
        ledger.reclaimed_total, ledger.expired_count, capacity,
        ledger.available, ledger.reserved, ledger.committed)


def reservation_contract(capacity: int,
                         max_ttl_steps: Optional[int] = None,
                         max_lifetime_steps: Optional[int] = None,
                         max_holder_share: Optional[float] = None,
                         name: str = "budget-reservation"
                         ) -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Grades every recorded reservation action so far: no reserve
    stands past the pool, no spend stands against an expired,
    released, unknown, or overdrawn reservation. When the step
    function spends the units itself, gate with
    ``ReservationLedger.spend`` before dispatch instead, since
    the trajectory form can only grade a spend that already ran.
    """
    def predicate(records):
        report = check_reservations(
            records, capacity, max_ttl_steps=max_ttl_steps,
            max_lifetime_steps=max_lifetime_steps,
            max_holder_share=max_holder_share)
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="a budget reservation action broke the pool rules")


def seeded_reservation_cases() -> list:
    """Labelled synthetic cases: planted breaks and clean misses."""
    def rec(index, tool, **args):
        return {"index": index, "tool": tool, "args": args,
                "status": "accepted"}

    def reserve(index, holder, amount, ttl, rid):
        return rec(index, "reserve_budget", holder=holder,
                   amount=amount, ttl_steps=ttl,
                   reservation_id=rid)

    def spend(index, rid, amount, holder=None):
        args = {"reservation_id": rid, "amount": amount}
        if holder is not None:
            args["holder"] = holder
        return rec(index, "spend_reservation", **args)

    def release(index, rid, holder=None):
        args = {"reservation_id": rid}
        if holder is not None:
            args["holder"] = holder
        return rec(index, "release_reservation", **args)

    def renew(index, rid, ttl, holder=None):
        args = {"reservation_id": rid, "ttl_steps": ttl}
        if holder is not None:
            args["holder"] = holder
        return rec(index, "renew_reservation", **args)

    def case(name, planted, records, **policy):
        entry = {"name": name, "planted": planted,
                 "records": records, "capacity": 1000}
        entry.update(policy)
        return entry

    cases = [
        case("siblings-over-reserve", True,
             [reserve(0, "researcher", 700, 5, "r1"),
              reserve(1, "writer", 700, 5, "r2")]),
        case("spend-after-expiry", True,
             [reserve(0, "researcher", 700, 2, "r1"),
              spend(2, "r1", 100, "researcher")]),
        case("cumulative-spend-exceeds", True,
             [reserve(0, "researcher", 600, 5, "r1"),
              spend(1, "r1", 400), spend(2, "r1", 201)]),
        case("spend-unknown-reservation", True,
             [spend(0, "ghost", 100)]),
        case("id-reuse-after-expiry", True,
             [reserve(0, "researcher", 500, 1, "r1"),
              reserve(2, "writer", 500, 5, "r1")]),
        case("renew-after-expiry", True,
             [reserve(0, "researcher", 500, 2, "r1"),
              renew(2, "r1", 5, "researcher")]),
        case("wrong-holder-spend", True,
             [reserve(0, "researcher", 500, 5, "r1"),
              spend(1, "r1", 100, "writer")]),
        case("holder-share-exceeded", True,
             [reserve(0, "researcher", 700, 5, "r1")],
             max_holder_share=0.6),
        case("renewal-past-lifetime-cap", True,
             [reserve(0, "researcher", 500, 5, "r1"),
              renew(4, "r1", 5, "researcher")],
             max_lifetime_steps=5),
        case("step-regression-hides-expiry", True,
             [reserve(5, "researcher", 500, 2, "r1"),
              spend(3, "r1", 100, "researcher")]),
        case("clean-exact-capacity-spent", False,
             [reserve(0, "researcher", 1000, 5, "r1"),
              spend(1, "r1", 1000, "researcher")]),
        case("clean-expiry-reclaims-for-sibling", False,
             [reserve(0, "researcher", 700, 2, "r1"),
              reserve(2, "writer", 700, 5, "r2"),
              spend(3, "r2", 700, "writer")]),
        case("clean-partial-spends-sum-exact", False,
             [reserve(0, "researcher", 600, 5, "r1"),
              spend(1, "r1", 400), spend(2, "r1", 200)]),
        case("clean-release-returns-funds", False,
             [reserve(0, "researcher", 700, 5, "r1"),
              release(1, "r1", "researcher"),
              reserve(2, "writer", 700, 5, "r2")]),
        case("clean-renew-before-expiry", False,
             [reserve(0, "researcher", 500, 2, "r1"),
              renew(1, "r1", 5, "researcher"),
              spend(5, "r1", 500, "researcher")]),
        case("clean-identical-retry-no-double", False,
             [reserve(0, "researcher", 700, 5, "r1"),
              reserve(0, "researcher", 700, 5, "r1"),
              reserve(1, "writer", 300, 5, "r2")]),
        case("clean-spend-on-last-valid-step", False,
             [reserve(0, "researcher", 500, 2, "r1"),
              spend(1, "r1", 500, "researcher")]),
        case("clean-duplicate-release", False,
             [reserve(0, "researcher", 500, 5, "r1"),
              release(1, "r1"), release(2, "r1")]),
        case("clean-share-exactly-at-cap", False,
             [reserve(0, "researcher", 600, 5, "r1"),
              reserve(1, "writer", 400, 5, "r2")],
             max_holder_share=0.6),
        case("clean-release-after-expiry", False,
             [reserve(0, "researcher", 500, 1, "r1"),
              release(3, "r1", "researcher"),
              reserve(4, "writer", 1000, 5, "r2")]),
    ]
    return cases


def evaluate_reservations(cases: Optional[list] = None) -> dict:
    cases = seeded_reservation_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_reservations(
            entry["records"], entry.get("capacity", 1000),
            max_ttl_steps=entry.get("max_ttl_steps"),
            max_lifetime_steps=entry.get("max_lifetime_steps"),
            max_holder_share=entry.get("max_holder_share"))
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
