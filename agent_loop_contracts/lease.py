"""Lease and fencing contracts for shared resources.

Delegation narrows who may act, checkpoint and resume carry one run
across a restart, and fork-join merges branches that split on
purpose. None of them stops the oldest distributed systems failure
in a loop with more than one worker: worker A takes a lease on a
record, pauses long enough for the lease to expire, worker B takes
over and writes, then A wakes up still believing it owns the record
and writes over B. Every step is locally legal. The harm is that a
stale holder acted after its authority ended, and a plain lock check
at acquire time cannot see it, because A really did hold the lock
when it checked.

The answer is a fencing token. Every lease on a resource carries a
token, and tokens for one resource only ever increase: a takeover,
a re-acquire after release, and a re-acquire after expiry all mint a
strictly higher token, never a reused one. A write is authorised
only when it presents the highest token issued for that resource,
from the holder that token was issued to, while the lease is still
live. A paused worker that wakes up presents an older token and is
fenced out by arithmetic, not by timing luck. Renewal keeps the
same token, because the holder never lost authority, but renewal
after expiry is refused: authority that lapsed must be re-acquired
at a higher token, so writes from the lapsed period stay fenced.

``LeaseLedger`` is the authority. ``acquire`` mints the next token
or refuses while another holder's lease is live, and the same
holder acquiring again renews instead of fencing itself.
``authorize_write`` is the pre-write gate: it checks holder, token,
release, and expiry before ``apply`` runs, so a fenced write never
happens. The step clock only moves forward per resource; a call
presenting an earlier step than one already seen is refused, since
a stale clock is how an expired lease looks live again.

``check_leases`` grades a recorded run, trace, or record list after
the fact. Lease records use the tool names ``acquire_lease``,
``renew_lease``, and ``release_lease`` unless renamed, with
``resource``, ``holder`` (or ``actor``), ``fencing_token``, and
``ttl_steps`` or ``expires_step`` in ``args``. A write record is a
tool named in ``write_tools``, or, without that list, any other
record presenting a ``resource`` and a ``fencing_token``. Findings
name the exact failure: ``overlapping_lease``,
``token_regression``, ``stale_write``, ``unknown_token_write``,
``write_without_lease``, ``write_without_token``,
``wrong_holder_write``, ``lease_id_mismatch``, ``expired_write``,
``write_after_release``, ``release_by_non_holder``,
``release_without_lease``, ``stale_renew``, ``unknown_token_renew``,
``wrong_holder_renew``, ``renew_after_expiry``,
``renew_after_release``, ``renew_without_lease``, and
``invalid_lease_record``. An identical re-acquire by the live holder
is a retry and extends the lease, and a duplicate release reports
at info severity, because releasing twice harms nothing.
``lease_contract`` packages the grading as a trajectory contract.

Honest limits. Fencing only works when every writer presents its
token to a gate that checks it, here ``authorize_write`` or the
resource itself storing the highest token seen. A write that
bypasses the gate is invisible to the ledger and visible to
``check_leases`` only if the trace recorded it with its token. The
holder name is trusted as recorded; wire it to framework identity,
not model output. Step indexes are the expiry clock, so a lease
with a step ttl says nothing about wall time, and a holder that
never renews and never writes simply lets the lease lapse. Tokens
must increase, but they need not be consecutive, so a gap is not a
finding. This proves authority was current when checked, not that
the write itself was wise.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")
ACQUIRE_TOOLS = ("acquire_lease",)
RENEW_TOOLS = ("renew_lease",)
RELEASE_TOOLS = ("release_lease",)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


@dataclass(frozen=True)
class LeaseGrant:
    """One lease: a holder, a resource, and its fencing token."""

    lease_id: str
    resource: str
    holder: str
    fencing_token: int
    issued_step: int = 0
    ttl_steps: Optional[int] = None

    def __post_init__(self):
        for label, value in (("lease_id", self.lease_id),
                             ("resource", self.resource),
                             ("holder", self.holder)):
            if not _is_name(value):
                raise ValueError("%s must be a non-empty string" % label)
        if not _is_int(self.fencing_token) or self.fencing_token < 1:
            raise ValueError("fencing_token must be an integer >= 1")
        if not _is_int(self.issued_step) or self.issued_step < 0:
            raise ValueError("issued_step must be an integer >= 0")
        if self.ttl_steps is not None and (
                not _is_int(self.ttl_steps) or self.ttl_steps < 1):
            raise ValueError("ttl_steps must be an integer >= 1 or None")

    @property
    def expires_step(self) -> Optional[int]:
        if self.ttl_steps is None:
            return None
        return self.issued_step + self.ttl_steps

    def is_live(self, step: int) -> bool:
        """Live from issue up to, not including, the expiry step."""
        if step < self.issued_step:
            return False
        return self.expires_step is None or step < self.expires_step

    @property
    def fingerprint(self) -> str:
        material = repr(_canonical({
            "lease_id": self.lease_id,
            "resource": self.resource,
            "holder": self.holder,
            "fencing_token": self.fencing_token,
            "issued_step": self.issued_step,
            "ttl_steps": self.ttl_steps,
        }))
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "lease_id": self.lease_id,
            "resource": self.resource,
            "holder": self.holder,
            "fencing_token": self.fencing_token,
            "issued_step": self.issued_step,
            "ttl_steps": self.ttl_steps,
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LeaseGrant":
        if not isinstance(data, dict):
            raise ValueError("lease grant must be a dict")
        allowed = {"lease_id", "resource", "holder", "fencing_token",
                   "issued_step", "ttl_steps", "fingerprint"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                "unknown lease grant fields: %r" % sorted(unknown))
        grant = cls(
            lease_id=data["lease_id"],
            resource=data["resource"],
            holder=data["holder"],
            fencing_token=data["fencing_token"],
            issued_step=data.get("issued_step", 0),
            ttl_steps=data.get("ttl_steps"),
        )
        if "fingerprint" in data and data["fingerprint"] != grant.fingerprint:
            raise ValueError(
                "lease grant fingerprint does not match contents")
        return grant


def issue_lease(resource: str, holder: str, fencing_token: int,
                issued_step: int = 0, ttl_steps: Optional[int] = None,
                lease_id: Optional[str] = None) -> LeaseGrant:
    """Issue one grant with a caller-chosen fencing token.

    Prefer ``LeaseLedger.acquire``, which mints tokens that only
    increase. This constructor exists for grants that arrive from
    an external lease service whose token sequence is its own.
    Without ``lease_id`` the id derives from the grant contents, so
    issuing the identical grant twice produces the same id and the
    duplicate reads as a retry instead of a second lease.
    """
    if lease_id is None:
        material = repr(_canonical({
            "resource": resource, "holder": holder,
            "fencing_token": fencing_token,
            "issued_step": issued_step, "ttl_steps": ttl_steps}))
        lease_id = "lease-" + hashlib.sha256(
            material.encode("utf-8")).hexdigest()[:12]
    return LeaseGrant(
        lease_id=lease_id, resource=resource, holder=holder,
        fencing_token=fencing_token, issued_step=issued_step,
        ttl_steps=ttl_steps)


@dataclass(frozen=True)
class LeaseFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    resource: Optional[str] = None
    holder: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"  # error or info

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "resource": self.resource, "holder": self.holder,
                "tool": self.tool, "severity": self.severity}


@dataclass(frozen=True)
class LeaseDecision:
    """The verdict for one acquire, renew, release, or write."""

    allowed: bool
    kind: str  # lease_acquired, write_authorized, or a finding kind
    message: str
    grant: Optional[LeaseGrant] = None
    resource: Optional[str] = None

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "grant": self.grant.to_dict() if self.grant else None,
                "resource": self.resource}


@dataclass
class LeaseReport:
    verdict: str
    findings: tuple = ()
    leases_checked: int = 0
    writes_checked: int = 0
    authorized_writes: int = 0
    resources: tuple = ()
    highest_tokens: dict = field(default_factory=dict)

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
                "leases_checked": self.leases_checked,
                "writes_checked": self.writes_checked,
                "authorized_writes": self.authorized_writes,
                "resources": list(self.resources),
                "highest_tokens": dict(self.highest_tokens)}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "leases checked: %d, writes checked: %d, "
            "authorized writes: %d" % (
                self.leases_checked, self.writes_checked,
                self.authorized_writes),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity, finding.kind,
                finding.message))
        return "\n".join(lines)


class LeaseLedger:
    """The fencing authority for a set of resources.

    Tokens are minted per resource and only increase, across
    release and expiry alike, so a token once superseded can never
    authorise a write again. ``authorize_write`` is the gate to
    call immediately before the write itself.
    """

    def __init__(self):
        self._current = {}   # resource -> LeaseGrant
        self._released = set()  # lease_ids released
        self._highest = {}   # resource -> highest token minted
        self._last_step = {}  # resource -> highest step seen

    def current(self, resource: str) -> Optional[LeaseGrant]:
        return self._current.get(resource)

    def highest_token(self, resource: str) -> int:
        return self._highest.get(resource, 0)

    def _check_clock(self, resource, step):
        """A finding kind when the step clock ran backwards."""
        last = self._last_step.get(resource)
        if last is not None and step < last:
            return ("step_regression",
                    "step %d for resource %r is earlier than step %d "
                    "already seen; a stale clock makes an expired "
                    "lease look live" % (step, resource, last))
        self._last_step[resource] = step
        return None

    @staticmethod
    def _invalid(resource, holder, step, ttl_steps=None,
                 fencing_token=None):
        if not _is_name(resource):
            return "resource must be a non-empty string"
        if not _is_name(holder):
            return "holder must be a non-empty string"
        if not _is_int(step) or step < 0:
            return "step must be an integer >= 0"
        if ttl_steps is not None and (
                not _is_int(ttl_steps) or ttl_steps < 1):
            return "ttl_steps must be an integer >= 1 or None"
        if fencing_token is not None and (
                not _is_int(fencing_token) or fencing_token < 1):
            return "fencing_token must be an integer >= 1"
        return None

    def _extended(self, grant: LeaseGrant, step: int,
                  ttl_steps: Optional[int]) -> LeaseGrant:
        """The same grant with expiry pushed out, never pulled in."""
        if ttl_steps is None or grant.expires_step is None:
            return grant
        expires = max(grant.expires_step, step + ttl_steps)
        return LeaseGrant(
            lease_id=grant.lease_id, resource=grant.resource,
            holder=grant.holder, fencing_token=grant.fencing_token,
            issued_step=grant.issued_step,
            ttl_steps=expires - grant.issued_step)

    def acquire(self, resource: str, holder: str, step: int,
                ttl_steps: Optional[int] = None) -> LeaseDecision:
        problem = self._invalid(resource, holder, step, ttl_steps)
        if problem:
            return LeaseDecision(False, "invalid_request", problem,
                                 resource=resource
                                 if _is_name(resource) else None)
        clock = self._check_clock(resource, step)
        if clock:
            return LeaseDecision(False, clock[0], clock[1],
                                 resource=resource)
        current = self._current.get(resource)
        if current is not None and current.lease_id not in self._released \
                and current.is_live(step):
            if current.holder != holder:
                return LeaseDecision(
                    False, "lease_held",
                    "resource %r is leased to %r at fencing token %d "
                    "until step %s; %r must wait or take over after "
                    "expiry" % (resource, current.holder,
                                current.fencing_token,
                                current.expires_step, holder),
                    grant=current, resource=resource)
            renewed = self._extended(current, step, ttl_steps)
            self._current[resource] = renewed
            return LeaseDecision(
                True, "lease_renewed",
                "%r already holds resource %r at fencing token %d; "
                "acquiring again renews instead of fencing itself"
                % (holder, resource, renewed.fencing_token),
                grant=renewed, resource=resource)
        token = self.highest_token(resource) + 1
        grant = issue_lease(resource, holder, token, issued_step=step,
                            ttl_steps=ttl_steps)
        self._current[resource] = grant
        self._highest[resource] = token
        return LeaseDecision(
            True, "lease_acquired",
            "%r holds resource %r at fencing token %d%s"
            % (holder, resource, token,
               "" if ttl_steps is None
               else ", live until step %d" % grant.expires_step),
            grant=grant, resource=resource)

    def _match(self, resource, holder, fencing_token, step, verb):
        """(grant, refusal) for renew and release against current."""
        current = self._current.get(resource)
        if current is None:
            return None, LeaseDecision(
                False, "%s_without_lease" % verb,
                "no lease on resource %r has ever been issued, so "
                "there is nothing to %s" % (resource, verb),
                resource=resource)
        if fencing_token < self.highest_token(resource):
            return None, LeaseDecision(
                False, "stale_%s" % verb,
                "fencing token %d for resource %r was superseded by "
                "token %d; the stale holder cannot %s a lease it no "
                "longer holds" % (fencing_token, resource,
                                  self.highest_token(resource), verb),
                grant=current, resource=resource)
        if fencing_token > self.highest_token(resource):
            return None, LeaseDecision(
                False, "unknown_token_%s" % verb,
                "fencing token %d for resource %r was never issued; "
                "highest issued is %d"
                % (fencing_token, resource,
                   self.highest_token(resource)),
                grant=current, resource=resource)
        if holder != current.holder:
            kind = "release_by_non_holder" if verb == "release" \
                else "wrong_holder_%s" % verb
            return None, LeaseDecision(
                False, kind,
                "resource %r is held by %r at fencing token %d, not "
                "by %r" % (resource, current.holder, fencing_token,
                           holder),
                grant=current, resource=resource)
        return current, None

    def renew(self, resource: str, holder: str, fencing_token: int,
              step: int, ttl_steps: int) -> LeaseDecision:
        problem = self._invalid(resource, holder, step, ttl_steps,
                                fencing_token)
        if problem or ttl_steps is None:
            return LeaseDecision(
                False, "invalid_request",
                problem or "renew requires ttl_steps",
                resource=resource if _is_name(resource) else None)
        clock = self._check_clock(resource, step)
        if clock:
            return LeaseDecision(False, clock[0], clock[1],
                                 resource=resource)
        current, refusal = self._match(
            resource, holder, fencing_token, step, "renew")
        if refusal:
            return refusal
        if current.lease_id in self._released:
            return LeaseDecision(
                False, "renew_after_release",
                "lease %r on resource %r was released; re-acquire "
                "at a higher fencing token"
                % (current.lease_id, resource),
                grant=current, resource=resource)
        if not current.is_live(step):
            return LeaseDecision(
                False, "renew_after_expiry",
                "lease on resource %r at fencing token %d expired "
                "at step %s; renewal after expiry would resurrect "
                "fenced authority, so re-acquire at a higher token"
                % (resource, fencing_token, current.expires_step),
                grant=current, resource=resource)
        renewed = self._extended(current, step, ttl_steps)
        self._current[resource] = renewed
        return LeaseDecision(
            True, "lease_renewed",
            "lease on resource %r renewed at fencing token %d, "
            "live until step %s"
            % (resource, fencing_token, renewed.expires_step),
            grant=renewed, resource=resource)

    def release(self, resource: str, holder: str, fencing_token: int,
                step: int) -> LeaseDecision:
        problem = self._invalid(resource, holder, step,
                                fencing_token=fencing_token)
        if problem:
            return LeaseDecision(False, "invalid_request", problem,
                                 resource=resource
                                 if _is_name(resource) else None)
        clock = self._check_clock(resource, step)
        if clock:
            return LeaseDecision(False, clock[0], clock[1],
                                 resource=resource)
        current, refusal = self._match(
            resource, holder, fencing_token, step, "release")
        if refusal:
            return refusal
        if current.lease_id in self._released:
            return LeaseDecision(
                True, "already_released",
                "lease on resource %r at fencing token %d was "
                "already released; releasing again harms nothing"
                % (resource, fencing_token),
                grant=current, resource=resource)
        self._released.add(current.lease_id)
        return LeaseDecision(
            True, "lease_released",
            "%r released resource %r at fencing token %d; the next "
            "holder mints a higher token"
            % (holder, resource, fencing_token),
            grant=current, resource=resource)

    def authorize_write(self, resource: str, holder: str,
                        fencing_token: int, step: int,
                        apply: Optional[Callable[[], Any]] = None
                        ) -> LeaseDecision:
        """The pre-write gate. ``apply`` runs only when authorised."""
        problem = self._invalid(resource, holder, step,
                                fencing_token=fencing_token)
        if problem:
            return LeaseDecision(False, "invalid_request", problem,
                                 resource=resource
                                 if _is_name(resource) else None)
        clock = self._check_clock(resource, step)
        if clock:
            return LeaseDecision(False, clock[0], clock[1],
                                 resource=resource)
        current = self._current.get(resource)
        if current is None:
            return LeaseDecision(
                False, "write_without_lease",
                "no lease on resource %r has ever been issued; a "
                "write presenting fencing token %d has no authority "
                "behind it" % (resource, fencing_token),
                resource=resource)
        if fencing_token < self.highest_token(resource):
            return LeaseDecision(
                False, "stale_write",
                "write to resource %r presents fencing token %d, "
                "superseded by token %d held by %r; the stale "
                "holder is fenced out"
                % (resource, fencing_token,
                   self.highest_token(resource), current.holder),
                grant=current, resource=resource)
        if fencing_token > self.highest_token(resource):
            return LeaseDecision(
                False, "unknown_token_write",
                "write to resource %r presents fencing token %d, "
                "which was never issued; highest issued is %d"
                % (resource, fencing_token,
                   self.highest_token(resource)),
                grant=current, resource=resource)
        if holder != current.holder:
            return LeaseDecision(
                False, "wrong_holder_write",
                "resource %r is held by %r at fencing token %d, "
                "not by %r" % (resource, current.holder,
                               fencing_token, holder),
                grant=current, resource=resource)
        if current.lease_id in self._released:
            return LeaseDecision(
                False, "write_after_release",
                "lease on resource %r at fencing token %d was "
                "released; released authority does not write"
                % (resource, fencing_token),
                grant=current, resource=resource)
        if not current.is_live(step):
            return LeaseDecision(
                False, "expired_write",
                "lease on resource %r at fencing token %d expired "
                "at step %s and the write arrives at step %d; "
                "re-acquire before writing"
                % (resource, fencing_token, current.expires_step,
                   step),
                grant=current, resource=resource)
        if apply is not None:
            try:
                apply()
            except Exception as exc:
                return LeaseDecision(
                    False, "write_failed",
                    "authorised write to resource %r raised %s: %s; "
                    "whether it landed is unknown, check the "
                    "resource before retrying"
                    % (resource, type(exc).__name__, exc),
                    grant=current, resource=resource)
        return LeaseDecision(
            True, "write_authorized",
            "%r writes resource %r at fencing token %d, the "
            "highest issued and still live"
            % (holder, resource, fencing_token),
            grant=current, resource=resource)


def _normalise_tools(tools, default):
    if tools is None:
        return tuple(default)
    if isinstance(tools, str):
        return (tools,)
    return tuple(tools)


def _lease_fields(args):
    """(resource, holder, token, lease_id, ttl, expires) from args."""
    resource = args.get("resource")
    holder = args.get("holder", args.get("actor"))
    token = args.get("fencing_token", args.get("token"))
    lease_id = args.get("lease_id")
    ttl = args.get("ttl_steps")
    expires = args.get("expires_step")
    return resource, holder, token, lease_id, ttl, expires


def check_leases(source: Any, write_tools: Optional[Iterable[str]] = None,
                 acquire_tools: Optional[Iterable[str]] = None,
                 renew_tools: Optional[Iterable[str]] = None,
                 release_tools: Optional[Iterable[str]] = None,
                 include_statuses: Optional[Iterable[str]] = None
                 ) -> LeaseReport:
    """Grade recorded lease events and writes for fencing.

    ``source`` is a run, a trace dict, or a record list. Records
    count when their status is accepted or repaired, or when they
    carry no status; a denied acquire never stood and neither
    raises nor lowers a token. Step indexes are the expiry clock.
    """
    acquires = _normalise_tools(acquire_tools, ACQUIRE_TOOLS)
    renews = _normalise_tools(renew_tools, RENEW_TOOLS)
    releases = _normalise_tools(release_tools, RELEASE_TOOLS)
    writes = None if write_tools is None else _normalise_tools(
        write_tools, ())
    statuses = tuple(include_statuses) if include_statuses is not None \
        else DEFAULT_STATUSES
    findings = []
    state = {}  # resource -> dict(holder, token, lease_id, expires, released)
    highest = {}
    leases_checked = writes_checked = authorized = 0

    def finding(kind, message, step, resource, holder, tool,
                severity="error"):
        findings.append(LeaseFinding(
            kind, "step %d: %s" % (step, message), step_index=step,
            resource=resource if _is_name(resource) else None,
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
        index = _field(record, "index")
        step = index if _is_int(index) else position
        resource, holder, token, lease_id, ttl, expires = \
            _lease_fields(args)
        current = state.get(resource) if _is_name(resource) else None
        top = highest.get(resource, 0) if _is_name(resource) else 0

        def expiry_from(step=step, ttl=ttl, expires=expires):
            if _is_int(expires):
                return expires
            if _is_int(ttl) and ttl >= 1:
                return step + ttl
            return None

        if tool in acquires:
            leases_checked += 1
            if not _is_name(resource) or not _is_name(holder) \
                    or not _is_int(token) or token < 1:
                finding("invalid_lease_record",
                        "acquire record names no usable resource, "
                        "holder, and fencing token",
                        step, resource, holder, tool)
                continue
            live = current is not None and not current["released"] \
                and (current["expires"] is None
                     or step < current["expires"])
            if token <= top:
                identical = current is not None and live \
                    and token == top and holder == current["holder"] \
                    and (lease_id is None
                         or lease_id == current["lease_id"])
                if identical:
                    new_expiry = expiry_from()
                    if new_expiry is not None and (
                            current["expires"] is None
                            or new_expiry > current["expires"]):
                        current["expires"] = new_expiry \
                            if current["expires"] is not None else None
                    continue
                finding("token_regression",
                        "acquire of resource %r by %r presents "
                        "fencing token %d, but token %d was already "
                        "issued; tokens only increase and are never "
                        "reused, so a stale holder could write "
                        "under a live token"
                        % (resource, holder, token, top),
                        step, resource, holder, tool)
                continue
            if live and holder != current["holder"]:
                finding("overlapping_lease",
                        "resource %r was leased to %r at fencing "
                        "token %d until step %s, but %r acquired it "
                        "at token %d while that lease stood"
                        % (resource, current["holder"],
                           current["token"], current["expires"],
                           holder, token),
                        step, resource, holder, tool)
            state[resource] = {
                "holder": holder, "token": token,
                "lease_id": lease_id, "expires": expiry_from(),
                "released": False}
            highest[resource] = token
            continue

        if tool in renews or tool in releases:
            verb = "renew" if tool in renews else "release"
            if not _is_name(resource) or not _is_name(holder) \
                    or not _is_int(token) or token < 1:
                finding("invalid_lease_record",
                        "%s record names no usable resource, holder, "
                        "and fencing token" % verb,
                        step, resource, holder, tool)
                continue
            if current is None:
                finding("%s_without_lease" % verb,
                        "%s of resource %r by %r at fencing token "
                        "%d, but no lease was ever issued"
                        % (verb, resource, holder, token),
                        step, resource, holder, tool)
                continue
            if token < top:
                kind = "stale_renew" if verb == "renew" \
                    else "release_by_non_holder"
                finding(kind,
                        "%s of resource %r by %r presents fencing "
                        "token %d, superseded by token %d held by "
                        "%r" % (verb, resource, holder, token, top,
                                current["holder"]),
                        step, resource, holder, tool)
                continue
            if token > top:
                kind = "unknown_token_renew" if verb == "renew" \
                    else "release_by_non_holder"
                finding(kind,
                        "%s of resource %r by %r presents fencing "
                        "token %d, which was never issued; highest "
                        "issued is %d"
                        % (verb, resource, holder, token, top),
                        step, resource, holder, tool)
                continue
            if holder != current["holder"]:
                kind = "wrong_holder_renew" if verb == "renew" \
                    else "release_by_non_holder"
                finding(kind,
                        "resource %r is held by %r at fencing token "
                        "%d, not by %r, so %r cannot %s it"
                        % (resource, current["holder"], token,
                           holder, holder, verb),
                        step, resource, holder, tool)
                continue
            if verb == "release":
                if current["released"]:
                    finding("duplicate_release",
                            "lease on resource %r at fencing token "
                            "%d was already released; releasing "
                            "again harms nothing" % (resource, token),
                            step, resource, holder, tool,
                            severity="info")
                else:
                    current["released"] = True
                continue
            if current["released"]:
                finding("renew_after_release",
                        "lease on resource %r at fencing token %d "
                        "was released; renewal cannot resurrect it, "
                        "re-acquire at a higher token"
                        % (resource, token),
                        step, resource, holder, tool)
                continue
            if current["expires"] is not None \
                    and step >= current["expires"]:
                finding("renew_after_expiry",
                        "lease on resource %r at fencing token %d "
                        "expired at step %d; renewal after expiry "
                        "would resurrect fenced authority"
                        % (resource, token, current["expires"]),
                        step, resource, holder, tool)
                continue
            new_expiry = expiry_from()
            if new_expiry is None:
                finding("invalid_lease_record",
                        "renew of resource %r names no ttl_steps "
                        "or expires_step, so it extends nothing"
                        % resource, step, resource, holder, tool)
                continue
            if current["expires"] is not None:
                current["expires"] = max(current["expires"], new_expiry)
            continue

        is_write = tool in writes if writes is not None else (
            _is_name(resource) and token is not None)
        if not is_write:
            continue
        writes_checked += 1
        if not _is_name(resource) or not _is_name(holder) \
                or not _is_int(token) or token < 1:
            finding("write_without_token",
                    "write tool %s ran without a usable resource, "
                    "holder, and fencing token, so nothing fences "
                    "it" % tool, step, resource, holder, tool)
            continue
        if current is None:
            finding("write_without_lease",
                    "write to resource %r by %r presents fencing "
                    "token %d, but no lease was ever issued"
                    % (resource, holder, token),
                    step, resource, holder, tool)
        elif token < top:
            finding("stale_write",
                    "write to resource %r by %r presents fencing "
                    "token %d, superseded by token %d held by %r; "
                    "the stale holder wrote after losing authority"
                    % (resource, holder, token, top,
                       current["holder"]),
                    step, resource, holder, tool)
        elif token > top:
            finding("unknown_token_write",
                    "write to resource %r by %r presents fencing "
                    "token %d, which was never issued; highest "
                    "issued is %d" % (resource, holder, token, top),
                    step, resource, holder, tool)
        elif holder != current["holder"]:
            finding("wrong_holder_write",
                    "resource %r is held by %r at fencing token "
                    "%d, not by %r" % (resource, current["holder"],
                                       token, holder),
                    step, resource, holder, tool)
        elif lease_id is not None and current["lease_id"] is not None \
                and lease_id != current["lease_id"]:
            finding("lease_id_mismatch",
                    "write to resource %r presents lease %r at "
                    "fencing token %d, but the live lease is %r"
                    % (resource, lease_id, token,
                       current["lease_id"]),
                    step, resource, holder, tool)
        elif current["released"]:
            finding("write_after_release",
                    "lease on resource %r at fencing token %d was "
                    "released before this write"
                    % (resource, token),
                    step, resource, holder, tool)
        elif current["expires"] is not None \
                and step >= current["expires"]:
            finding("expired_write",
                    "lease on resource %r at fencing token %d "
                    "expired at step %d and the write arrives at "
                    "step %d" % (resource, token, current["expires"],
                                 step),
                    step, resource, holder, tool)
        else:
            authorized += 1

    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    return LeaseReport(
        verdict, tuple(findings), leases_checked, writes_checked,
        authorized, tuple(sorted(highest)), dict(highest))


def lease_contract(write_tools: Optional[Iterable[str]] = None,
                   name: str = "lease") -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Grades every recorded lease event and write so far: tokens only
    increase, leases do not overlap, and no write stands under a
    stale, unknown, expired, released, or wrong-holder token. When
    the step function fires the write itself, gate with
    ``LeaseLedger.authorize_write`` before dispatch instead, since
    the trajectory form can only grade a write that already ran.
    """
    tools = None if write_tools is None else tuple(
        _normalise_tools(write_tools, ()))

    def predicate(records):
        report = check_leases(records, write_tools=tools)
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="a write stood under a stale, expired, or "
                "wrong-holder fencing token")


def seeded_lease_cases() -> list:
    """Labelled synthetic cases: planted breaks and clean near misses."""
    def acquire(index, holder, token, ttl=None, resource="record-1"):
        args = {"resource": resource, "holder": holder,
                "fencing_token": token,
                "lease_id": "lease-%s-%d" % (resource, token)}
        if ttl is not None:
            args["ttl_steps"] = ttl
        return {"index": index, "tool": "acquire_lease",
                "args": args, "status": "accepted"}

    def write(index, holder, token, resource="record-1"):
        return {"index": index, "tool": "write_record",
                "args": {"resource": resource, "holder": holder,
                         "fencing_token": token,
                         "lease_id": "lease-%s-%d" % (resource, token)},
                "status": "accepted"}

    def release(index, holder, token, resource="record-1"):
        return {"index": index, "tool": "release_lease",
                "args": {"resource": resource, "holder": holder,
                         "fencing_token": token},
                "status": "accepted"}

    def renew(index, holder, token, ttl, resource="record-1"):
        return {"index": index, "tool": "renew_lease",
                "args": {"resource": resource, "holder": holder,
                         "fencing_token": token, "ttl_steps": ttl},
                "status": "accepted"}

    def case(name, planted, records):
        return {"name": name, "planted": planted, "records": records,
                "write_tools": ("write_record",)}

    cases = [
        case("stale-write-after-takeover", True,
             [acquire(0, "worker-a", 1, ttl=2),
              acquire(2, "worker-b", 2, ttl=5),
              write(3, "worker-a", 1)]),
        case("overlapping-lease", True,
             [acquire(0, "worker-a", 1, ttl=10),
              acquire(1, "worker-b", 2, ttl=10)]),
        case("token-reuse-after-release", True,
             [acquire(0, "worker-a", 1), release(1, "worker-a", 1),
              acquire(2, "worker-b", 1)]),
        case("token-regression", True,
             [acquire(0, "worker-a", 3), release(1, "worker-a", 3),
              acquire(2, "worker-b", 2)]),
        case("expired-write", True,
             [acquire(0, "worker-a", 1, ttl=2),
              write(2, "worker-a", 1)]),
        case("write-without-lease", True,
             [write(0, "worker-a", 1)]),
        case("wrong-holder-write", True,
             [acquire(0, "worker-a", 1, ttl=10),
              write(1, "worker-b", 1)]),
        case("unknown-token-write", True,
             [acquire(0, "worker-a", 1, ttl=10),
              write(1, "worker-a", 9)]),
        case("release-by-non-holder", True,
             [acquire(0, "worker-a", 1, ttl=10),
              release(1, "worker-b", 1),
              write(2, "worker-a", 1)]),
        case("clean-acquire-write-release", False,
             [acquire(0, "worker-a", 1, ttl=2),
              write(1, "worker-a", 1),
              release(1, "worker-a", 1)]),
        case("clean-takeover-after-expiry", False,
             [acquire(0, "worker-a", 1, ttl=2),
              acquire(2, "worker-b", 2, ttl=5),
              write(3, "worker-b", 2)]),
        case("clean-takeover-after-release", False,
             [acquire(0, "worker-a", 1), release(1, "worker-a", 1),
              acquire(2, "worker-b", 2), write(3, "worker-b", 2)]),
        case("clean-renew-before-expiry", False,
             [acquire(0, "worker-a", 1, ttl=2),
              renew(1, "worker-a", 1, ttl=5),
              write(4, "worker-a", 1)]),
        case("clean-identical-reacquire-retry", False,
             [acquire(0, "worker-a", 1, ttl=5),
              acquire(1, "worker-a", 1, ttl=5),
              write(2, "worker-a", 1)]),
        case("clean-token-gap", False,
             [acquire(0, "worker-a", 1), release(1, "worker-a", 1),
              acquire(2, "worker-b", 5), write(3, "worker-b", 5)]),
        case("clean-duplicate-release", False,
             [acquire(0, "worker-a", 1), release(1, "worker-a", 1),
              release(2, "worker-a", 1)]),
        case("clean-two-resources-independent", False,
             [acquire(0, "worker-a", 1, ttl=5),
              acquire(1, "worker-b", 1, ttl=5, resource="record-2"),
              write(2, "worker-a", 1),
              write(3, "worker-b", 1, resource="record-2")]),
        case("clean-same-holder-refences-itself", False,
             [acquire(0, "worker-a", 1, ttl=10),
              acquire(1, "worker-a", 2, ttl=10),
              write(2, "worker-a", 2)]),
    ]
    return cases


def evaluate_leases(cases: Optional[list] = None) -> dict:
    cases = seeded_lease_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_leases(
            entry["records"], write_tools=entry.get("write_tools"))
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
