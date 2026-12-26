"""Approval contracts for irreversible tool calls.

Rollback restores local state. It cannot uncharge a card, unsend an
email, or undelete a record, so an irreversible tool needs consent
checked before dispatch, not a contract graded after the fact. The
usual failure is not a missing approval flag. It is consent that
drifts from the action it was given for: a person approves a charge
of 50, the loop charges 500; approval is granted once and spent
twice; approval is granted against one account balance and used
after the balance changed; approval never expires; the requester
approves their own request. A boolean ``approved`` in state catches
none of that.

An approval here is a grant bound to one exact action. The grant
names the approver, the requester, the tool, and the arguments, and
fingerprints them together with a type-sensitive canonical form, so
``50``, ``50.0``, ``True``, and ``"50"`` are different actions.
Dict order does not matter. Volatile argument fields, such as a
timestamp or an attempt counter, can be named in ``ignore_fields``
when they are not part of what was approved. The idempotency key is
part of the action unless ignored: approving one keyed operation is
not approving another.

A grant can also bind state keys. ``bound_keys`` snapshots those
values from the state at issue time, and the action is authorised
only while the state before the step still carries those exact
values. Keys outside the snapshot may change freely. Grants carry
an issue step, an optional expiry step (the expiry step itself is
still valid), and a use limit that defaults to one. Approver and
requester must differ when a requester is named: self-approval is
rejected at issue time and reported when it arrives serialised.

Two ways to use a grant. ``ApprovalLedger.authorize`` is the
pre-dispatch gate: call it before the tool runs, and it consumes a
use only when it allows the action. ``check_approvals`` grades a
recorded run, trace, or record list after the fact, and
``approval_contract`` packages that grading as a trajectory
contract for the runner. Findings name the exact failure:
``unapproved_tool``, ``action_mismatch`` (approval exists for the
tool but different arguments, with the differing keys named),
``approval_reuse``, ``expired_approval``,
``approval_not_yet_valid``, ``state_drift``, ``self_approval``,
``tampered_approval``, ``invalid_approval``, and
``duplicate_approval_id``. A grant nobody spent is reported as
``unused_approval`` at info severity, because an unspent approval
is worth seeing even though it broke nothing.

Honest limits. This grades recorded arguments and state, so an
argument the step did not record is invisible, and a tool the
caller does not name as protected is not gated. The fingerprint
proves the action matches the grant; it does not prove the named
approver really consented. Identity and signing belong to the
system that issues grants, and a grant store an attacker can write
to can mint consent that passes every check here. Step indexes are
the expiry clock, so wall time expiry needs the caller to map time
to steps or refuse stale grants before handing them over.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")


def _clean(args: Any, ignore_fields: Iterable[str]) -> dict:
    if args is None:
        args = {}
    if not isinstance(args, dict):
        args = {"value": args}
    drop = set(ignore_fields)
    return {k: v for k, v in args.items() if k not in drop}


def action_fingerprint(tool: str, args: Any = None,
                       ignore_fields: Iterable[str] = ()) -> str:
    """Short stable fingerprint of one exact action: tool plus args."""
    material = repr(_canonical(
        {"tool": tool, "args": _clean(args, ignore_fields)}))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ApprovalGrant:
    """Consent for one exact action, bound at issue time."""

    approval_id: str
    approver: str
    tool: str
    args: dict = field(default_factory=dict)
    requester: str = ""
    bound_state: dict = field(default_factory=dict)
    issued_step: int = 0
    expires_step: Optional[int] = None
    max_uses: int = 1
    ignore_fields: tuple = ()

    def __post_init__(self):
        for label, value in (("approval_id", self.approval_id),
                             ("approver", self.approver),
                             ("tool", self.tool)):
            if not isinstance(value, str) or not value:
                raise ValueError("%s must be a non-empty string" % label)
        if self.requester and self.requester == self.approver:
            raise ValueError(
                "approver %r cannot approve their own request"
                % self.approver)
        if not isinstance(self.args, dict):
            raise ValueError("args must be a dict")
        if not isinstance(self.bound_state, dict):
            raise ValueError("bound_state must be a dict")
        if self.issued_step < 0:
            raise ValueError("issued_step must not be negative")
        if self.expires_step is not None \
                and self.expires_step < self.issued_step:
            raise ValueError("expires_step is before issued_step")
        if self.max_uses < 1:
            raise ValueError("max_uses must be at least 1")

    @property
    def fingerprint(self) -> str:
        material = repr(_canonical({
            "approval_id": self.approval_id,
            "approver": self.approver,
            "requester": self.requester,
            "tool": self.tool,
            "args": _clean(self.args, self.ignore_fields),
            "bound_state": self.bound_state,
            "issued_step": self.issued_step,
            "expires_step": self.expires_step,
            "max_uses": self.max_uses,
            "ignore_fields": sorted(self.ignore_fields),
        }))
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "approval_id": self.approval_id,
            "approver": self.approver,
            "requester": self.requester,
            "tool": self.tool,
            "args": copy.deepcopy(self.args),
            "bound_state": copy.deepcopy(self.bound_state),
            "issued_step": self.issued_step,
            "expires_step": self.expires_step,
            "max_uses": self.max_uses,
            "ignore_fields": list(self.ignore_fields),
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ApprovalGrant":
        allowed = {"approval_id", "approver", "requester", "tool",
                   "args", "bound_state", "issued_step", "expires_step",
                   "max_uses", "ignore_fields", "fingerprint"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                "unknown approval fields: %r" % sorted(unknown))
        grant = cls(
            approval_id=data["approval_id"],
            approver=data["approver"],
            tool=data["tool"],
            args=copy.deepcopy(data.get("args") or {}),
            requester=data.get("requester") or "",
            bound_state=copy.deepcopy(data.get("bound_state") or {}),
            issued_step=int(data.get("issued_step", 0)),
            expires_step=data.get("expires_step"),
            max_uses=int(data.get("max_uses", 1)),
            ignore_fields=tuple(data.get("ignore_fields") or ()),
        )
        if "fingerprint" in data and data["fingerprint"] != grant.fingerprint:
            raise ValueError(
                "approval fingerprint does not match contents")
        return grant


def issue_approval(approver: str, tool: str, args: Any = None,
                   requester: str = "", approval_id: Optional[str] = None,
                   state: Optional[dict] = None,
                   bound_keys: Iterable[str] = (),
                   issued_step: int = 0,
                   ttl_steps: Optional[int] = None,
                   expires_step: Optional[int] = None,
                   max_uses: int = 1,
                   ignore_fields: Iterable[str] = ()) -> ApprovalGrant:
    """Issue a grant for one exact action.

    ``bound_keys`` snapshots values from ``state``; the action is
    authorised only while those values still stand. ``ttl_steps``
    counts from ``issued_step`` and the expiry step itself is
    valid. Without ``approval_id`` the id derives from the grant
    contents, so issuing the identical grant twice produces the
    same id and the checker reports the duplicate instead of
    silently doubling the uses.
    """
    if ttl_steps is not None and expires_step is not None:
        raise ValueError("pass ttl_steps or expires_step, not both")
    if ttl_steps is not None:
        if ttl_steps < 0:
            raise ValueError("ttl_steps must not be negative")
        expires_step = issued_step + ttl_steps
    bound_state = {}
    for key in bound_keys:
        if state is None or key not in state:
            raise ValueError(
                "cannot bind key %r, it is not in the issue state" % key)
        bound_state[key] = copy.deepcopy(state[key])
    clean_args = copy.deepcopy(_clean(args, ()))
    if approval_id is None:
        material = repr(_canonical({
            "approver": approver, "requester": requester, "tool": tool,
            "args": _clean(clean_args, ignore_fields),
            "bound_state": bound_state, "issued_step": issued_step,
            "expires_step": expires_step, "max_uses": max_uses,
            "ignore_fields": sorted(ignore_fields)}))
        approval_id = "appr-" + hashlib.sha256(
            material.encode("utf-8")).hexdigest()[:12]
    return ApprovalGrant(
        approval_id=approval_id, approver=approver, tool=tool,
        args=clean_args, requester=requester, bound_state=bound_state,
        issued_step=issued_step, expires_step=expires_step,
        max_uses=max_uses, ignore_fields=tuple(ignore_fields))


@dataclass(frozen=True)
class ApprovalFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    approval_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"  # error or info

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "approval_id": self.approval_id, "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class ApprovalDecision:
    """The pre-dispatch verdict for one proposed action."""

    allowed: bool
    kind: str  # approved, not_protected, or a finding kind
    message: str
    approval_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "approval_id": self.approval_id}


@dataclass
class ApprovalReport:
    verdict: str  # ok or violated
    findings: tuple = ()
    uses: dict = field(default_factory=dict)
    protected_checked: int = 0
    approvals_checked: int = 0

    @property
    def ok(self) -> bool:
        return self.verdict == "ok"

    @property
    def errors(self) -> list:
        return [f for f in self.findings if f.severity == "error"]

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ok": self.ok,
                "findings": [f.to_dict() for f in self.findings],
                "uses": dict(self.uses),
                "protected_checked": self.protected_checked,
                "approvals_checked": self.approvals_checked}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "protected steps checked: %d against %d approval(s)"
            % (self.protected_checked, self.approvals_checked),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity, finding.kind,
                finding.message))
        return "\n".join(lines)


def _parse_grants(approvals: Iterable[Any]):
    """Grants plus findings for serialised grants that do not hold."""
    grants = []
    findings = []
    seen = {}
    for entry in approvals or ():
        if isinstance(entry, ApprovalGrant):
            grant = entry
        elif isinstance(entry, dict):
            if entry.get("requester") and \
                    entry.get("requester") == entry.get("approver"):
                findings.append(ApprovalFinding(
                    "self_approval",
                    "approval %r was issued by its own requester %r"
                    % (entry.get("approval_id"), entry.get("approver")),
                    approval_id=entry.get("approval_id"),
                    tool=entry.get("tool")))
                continue
            try:
                grant = ApprovalGrant.from_dict(entry)
            except (ValueError, KeyError, TypeError) as exc:
                kind = "tampered_approval" if "fingerprint" in str(exc) \
                    else "invalid_approval"
                findings.append(ApprovalFinding(
                    kind, "approval %r does not hold: %s"
                    % (entry.get("approval_id"), exc),
                    approval_id=entry.get("approval_id"),
                    tool=entry.get("tool")))
                continue
        else:
            findings.append(ApprovalFinding(
                "invalid_approval",
                "approval entry %r is not a grant or a grant dict"
                % (entry,)))
            continue
        if grant.approval_id in seen:
            same = seen[grant.approval_id].fingerprint == grant.fingerprint
            findings.append(ApprovalFinding(
                "duplicate_approval_id",
                "approval id %r appears twice%s; only the first counts"
                % (grant.approval_id,
                   " with identical contents" if same
                   else " with different contents"),
                approval_id=grant.approval_id, tool=grant.tool))
            continue
        seen[grant.approval_id] = grant
        grants.append(grant)
    grants.sort(key=lambda g: g.approval_id)
    return grants, findings


def _drifted_keys(grant: ApprovalGrant, state_before: Any) -> list:
    if not grant.bound_state:
        return []
    if not isinstance(state_before, dict):
        return sorted(grant.bound_state)
    drifted = []
    for key, approved in grant.bound_state.items():
        if key not in state_before or _canonical(
                state_before[key]) != _canonical(approved):
            drifted.append(key)
    return sorted(drifted)


def _differing_keys(grant: ApprovalGrant, args: Any) -> list:
    approved = _clean(grant.args, grant.ignore_fields)
    proposed = _clean(args, grant.ignore_fields)
    return sorted(
        key for key in set(approved) | set(proposed)
        if _canonical(approved.get(key)) != _canonical(proposed.get(key))
        or (key in approved) != (key in proposed))


def _match(grants: list, uses: dict, tool: str, args: Any,
           state_before: Any, step_index: int):
    """One action against the grants. Returns (grant, kind, message).

    A grant is returned only when the action may proceed; the
    caller consumes the use. Otherwise kind names the closest
    failure, so a spent grant reports reuse rather than a bare
    missing approval.
    """
    same_tool = [g for g in grants if g.tool == tool]
    if not same_tool:
        return None, "unapproved_tool", \
            "tool %r ran with no approval for it" % tool
    exact = [g for g in same_tool
             if action_fingerprint(tool, args, g.ignore_fields)
             == action_fingerprint(tool, g.args, g.ignore_fields)]
    if not exact:
        closest = min(same_tool,
                      key=lambda g: (len(_differing_keys(g, args)),
                                     g.approval_id))
        return None, "action_mismatch", (
            "approval %r covers %r with different arguments; "
            "differing keys: %s"
            % (closest.approval_id, tool,
               ", ".join(_differing_keys(closest, args)) or "none"))
    refusals = []
    for grant in exact:
        if step_index < grant.issued_step:
            refusals.append((3, grant, "approval_not_yet_valid",
                             "approval %r is not valid until step %d, "
                             "action at step %d"
                             % (grant.approval_id, grant.issued_step,
                                step_index)))
            continue
        if grant.expires_step is not None \
                and step_index > grant.expires_step:
            refusals.append((2, grant, "expired_approval",
                             "approval %r expired after step %d, "
                             "action at step %d"
                             % (grant.approval_id, grant.expires_step,
                                step_index)))
            continue
        drifted = _drifted_keys(grant, state_before)
        if drifted:
            refusals.append((1, grant, "state_drift",
                             "approval %r was issued against state "
                             "keys %s that no longer stand"
                             % (grant.approval_id, ", ".join(drifted))))
            continue
        if uses.get(grant.approval_id, 0) >= grant.max_uses:
            refusals.append((0, grant, "approval_reuse",
                             "approval %r allows %d use(s) and is "
                             "already spent" % (grant.approval_id,
                                                 grant.max_uses)))
            continue
        return grant, "approved", \
            "approval %r covers this exact action" % grant.approval_id
    refusals.sort(key=lambda item: (item[0], item[1].approval_id))
    _, grant, kind, message = refusals[0]
    return None, kind, message


class ApprovalLedger:
    """Pre-dispatch gate over a set of grants.

    Call ``authorize`` before a protected tool runs. A use is
    consumed only when the action is allowed, so a refused attempt
    does not burn the approval. Tools outside ``protected_tools``
    pass as ``not_protected``; the default protects every tool a
    grant names, so name the protected set explicitly when a tool
    must never run unapproved even with no grant issued yet.
    """

    def __init__(self, approvals: Iterable[Any],
                 protected_tools: Optional[Iterable[str]] = None):
        self.grants, self.grant_findings = _parse_grants(approvals)
        if protected_tools is None:
            protected_tools = {g.tool for g in self.grants}
        elif isinstance(protected_tools, str):
            protected_tools = {protected_tools}
        self.protected_tools = frozenset(protected_tools)
        self.uses = {g.approval_id: 0 for g in self.grants}

    def authorize(self, tool: str, args: Any = None,
                  state: Optional[dict] = None,
                  step_index: int = 0) -> ApprovalDecision:
        if tool not in self.protected_tools:
            return ApprovalDecision(
                True, "not_protected",
                "tool %r is not approval protected" % tool)
        grant, kind, message = _match(
            self.grants, self.uses, tool, args, state, step_index)
        if grant is None:
            return ApprovalDecision(False, kind, message)
        self.uses[grant.approval_id] += 1
        return ApprovalDecision(True, kind, message, grant.approval_id)


def check_approvals(source: Any, approvals: Iterable[Any],
                    protected_tools: Optional[Iterable[str]] = None,
                    include_statuses: Optional[Iterable[str]] = None
                    ) -> ApprovalReport:
    """Grade recorded steps against approval grants.

    ``source`` is a run, a trace dict, or a record list. Steps
    whose status is accepted or repaired count by default, as do
    raw records with no status; pass ``include_statuses`` when a
    violated step may still have fired its external effect. The
    default protected set is every tool a grant names.
    """
    grants, findings = _parse_grants(approvals)
    if protected_tools is None:
        protected = {g.tool for g in grants}
    elif isinstance(protected_tools, str):
        protected = {protected_tools}
    else:
        protected = set(protected_tools)
    statuses = tuple(include_statuses) if include_statuses is not None \
        else DEFAULT_STATUSES
    uses = {g.approval_id: 0 for g in grants}
    checked = 0
    for position, record in enumerate(_records_of(source)):
        status = _field(record, "status")
        if status is not None and status not in statuses:
            continue
        tool = _field(record, "tool")
        if tool not in protected:
            continue
        checked += 1
        index = _field(record, "index")
        step_index = index if isinstance(index, int) \
            and not isinstance(index, bool) else position
        grant, kind, message = _match(
            grants, uses, tool, _field(record, "args") or {},
            _field(record, "state_before"), step_index)
        if grant is None:
            findings.append(ApprovalFinding(
                kind, "step %d: %s" % (step_index, message),
                step_index=step_index, tool=tool))
        else:
            uses[grant.approval_id] += 1
    for grant in grants:
        if uses[grant.approval_id] == 0:
            findings.append(ApprovalFinding(
                "unused_approval",
                "approval %r for %r was never spent"
                % (grant.approval_id, grant.tool),
                approval_id=grant.approval_id, tool=grant.tool,
                severity="info"))
    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    return ApprovalReport(verdict, tuple(findings), uses, checked,
                          len(grants))


def approval_contract(approvals: Iterable[Any],
                      protected_tools: Optional[Iterable[str]] = None,
                      name: str = "approval") -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    The runner grades after a step is proposed and refuses to let
    an unapproved state stand. That is a backstop, not a dispatch
    gate: if the step function already fired the external effect,
    use ``ApprovalLedger.authorize`` before dispatch instead.
    """
    grants = list(approvals)

    def predicate(records):
        report = check_approvals(records, grants, protected_tools)
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="protected tool ran without matching approval")


def seeded_approval_cases() -> list:
    """Labelled synthetic cases: planted breaks and clean near misses."""
    def record(tool, args, index, state_before=None):
        return {"index": index, "tool": tool, "args": args,
                "state_before": state_before or {}, "status": "accepted"}

    def case(name, planted, records, approvals, protected=None):
        return {"name": name, "planted": planted, "records": records,
                "approvals": approvals, "protected_tools": protected}

    charge50 = issue_approval(
        "manager", "charge", {"amount": 50, "account": "a1"},
        requester="loop", approval_id="appr-charge-50")
    cases = [
        case("unapproved-tool", True,
             [record("charge", {"amount": 50}, 0)], [],
             protected=["charge"]),
        case("amount-changed", True,
             [record("charge", {"amount": 500, "account": "a1"}, 0)],
             [charge50]),
        case("approval-spent-twice", True,
             [record("charge", {"amount": 50, "account": "a1"}, 0),
              record("charge", {"amount": 50, "account": "a1"}, 1)],
             [charge50]),
        case("expired-approval", True,
             [record("charge", {"amount": 50, "account": "a1"}, 6)],
             [issue_approval("manager", "charge",
                             {"amount": 50, "account": "a1"},
                             requester="loop", approval_id="appr-ttl",
                             issued_step=1, ttl_steps=3)]),
        case("state-drifted", True,
             [record("charge", {"amount": 50, "account": "a1"}, 0,
                     {"balance": 20})],
             [issue_approval("manager", "charge",
                             {"amount": 50, "account": "a1"},
                             requester="loop", approval_id="appr-bound",
                             state={"balance": 100},
                             bound_keys=["balance"])]),
        case("self-approval", True,
             [record("charge", {"amount": 50, "account": "a1"}, 0)],
             [{"approval_id": "appr-self", "approver": "loop",
               "requester": "loop", "tool": "charge",
               "args": {"amount": 50, "account": "a1"}}]),
        case("tampered-grant", True,
             [record("charge", {"amount": 500, "account": "a1"}, 0)],
             [dict(charge50.to_dict(),
                   args={"amount": 500, "account": "a1"})]),
        case("duplicate-id", True,
             [record("charge", {"amount": 50, "account": "a1"}, 0),
              record("charge", {"amount": 50, "account": "a1"}, 1)],
             [charge50, charge50]),
        case("clean-exact", False,
             [record("charge", {"account": "a1", "amount": 50}, 0)],
             [charge50]),
        case("clean-expiry-boundary", False,
             [record("charge", {"amount": 50, "account": "a1"}, 4)],
             [issue_approval("manager", "charge",
                             {"amount": 50, "account": "a1"},
                             requester="loop", approval_id="appr-ttl",
                             issued_step=1, ttl_steps=3)]),
        case("clean-two-uses", False,
             [record("charge", {"amount": 50, "account": "a1"}, 0),
              record("charge", {"amount": 50, "account": "a1"}, 1)],
             [issue_approval("manager", "charge",
                             {"amount": 50, "account": "a1"},
                             requester="loop", approval_id="appr-two",
                             max_uses=2)]),
        case("clean-volatile-field", False,
             [record("charge", {"amount": 50, "account": "a1",
                                "attempt": 2}, 0)],
             [issue_approval("manager", "charge",
                             {"amount": 50, "account": "a1",
                              "attempt": 1},
                             requester="loop", approval_id="appr-vol",
                             ignore_fields=["attempt"])]),
        case("clean-unprotected-tool", False,
             [record("search", {"query": "receipt"}, 0)],
             [charge50]),
        case("clean-bound-state-holds", False,
             [record("charge", {"amount": 50, "account": "a1"}, 0,
                     {"balance": 100, "note": "changed freely"})],
             [issue_approval("manager", "charge",
                             {"amount": 50, "account": "a1"},
                             requester="loop", approval_id="appr-bound",
                             state={"balance": 100},
                             bound_keys=["balance"])]),
        case("clean-second-grant", False,
             [record("charge", {"amount": 50, "account": "a1"}, 0),
              record("charge", {"amount": 50, "account": "a1"}, 1)],
             [charge50,
              issue_approval("manager", "charge",
                             {"amount": 50, "account": "a1"},
                             requester="loop",
                             approval_id="appr-charge-50-b")]),
        case("clean-type-exact", False,
             [record("charge", {"amount": 50, "account": "a1"}, 0)],
             [issue_approval("manager", "charge",
                             {"amount": 50, "account": "a1"},
                             requester="loop", approval_id="appr-type")]),
    ]
    return cases


def evaluate_approvals(cases: Optional[list] = None) -> dict:
    cases = seeded_approval_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_approvals(entry["records"], entry["approvals"],
                                 entry.get("protected_tools"))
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
