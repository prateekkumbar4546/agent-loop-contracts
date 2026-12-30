"""Context compaction fidelity contracts for agent loops.

A long-running loop eventually compacts its history: the
transcript is replaced by a summary and the run continues
from the summary. The failures are quiet because the
summary still reads like a summary. A constraint the user
stated once is dropped, so the loop later does the thing
it was told never to do. A negated commitment is carried
as an affirmed one, so "do not book the refund yet"
becomes "book the refund". An identifier is paraphrased
into a different identifier, and the next tool call acts
on the wrong record. A commitment nobody made is
invented, and the loop spends effort honouring it. A
value that was superseded hours ago is carried instead of
its replacement, so the stale value silently wins. An
unresolved item is written up as settled. Provenance is
stripped, so a later step cannot tell a user instruction
from a tool result.

The mechanism here is a pinned-fact ledger checked at
compaction time. Facts that must survive are declared as
they arise, each with a kind (commitment, constraint,
identifier, unresolved, or value), a key naming the slot
it fills, its exact value, its polarity, and the source
it came from. Declaring a new fact for a slot supersedes
the old one, so the ledger always knows which value is
current and which values are stale. An unresolved fact
stops being pinned only when a resolution is recorded.
A proposed compaction then declares what it carries, fact
by fact, and the ledger refuses it when a pinned fact is
dropped, carried with flipped polarity, carried with an
altered value, carried at a superseded version, closed
without a resolution, or stripped of its provenance, and
when the summary carries a fact that was never declared
or grows past the declared share of the source it
replaces. An accepted compaction becomes the new
baseline: non-pinned facts it did not carry retire, and
the next compaction is checked against what survived, so
drift across repeated compactions is caught at each step
instead of compounding.

``CompactionPolicy`` declares the shape. The maximum
summary ratio is required, because a compaction bound is
meaningless without the share of the source its owner
chose to keep; which kinds are pinned, whether provenance
must be carried, and whether undeclared facts may appear
are declared switches, and what the policy does not pin
is not judged: with only constraints pinned, a dropped
value retires silently and the decision still reports the
drop. Policies serialise with ``to_dict`` and
``from_dict``, unknown fields rejected, fingerprint
verified against contents.

``CompactionLedger`` is the live gate. ``declare_fact``
pins a fact and supersedes any earlier fact in the same
slot. ``resolve_fact`` records the resolution that lets
an unresolved fact stop being pinned.
``propose_compaction`` checks one summary against every
pinned fact and either accepts it as the new baseline or
refuses it naming every break found.
``audit_compaction`` runs the same check without mutating
anything. Refusals mutate nothing except the checked and
rejected counters a refusal is supposed to move, and the
step clock only moves forward.

``check_compaction`` grades a recorded run, trace, or
record list after the fact. Records name ``declare_fact``,
``resolve_fact``, or ``propose_compaction``, or carry an
``action`` of declare, resolve, or compact in ``args``,
nested under ``args["compaction"]`` or flat. Findings name
the failure, and ``compaction_contract`` packages the
grading as a trajectory contract.

Honest limits. This checks declared facts against a
declared carry list, not the summary prose itself. A
summary that lists every pinned fact faithfully in its
carry list and then contradicts one in its free text
passes here; binding the prose to the carry list is the
caller's extraction problem, and a fact nobody declared
cannot be protected. Values compare exactly, so a
faithful paraphrase of a value is refused as altered
unless the declared value is already the canonical form
the summary carries; identifiers want exactness, prose
values want canonicalisation before declaration.
Polarity is binary, so hedged commitments ("probably",
"if the price holds") flatten to affirmed or negated and
the hedge is invisible. Provenance is a label compared
for equality, not a proof of origin: a summary can carry
the right label for the wrong reason. The ratio bound
measures characters, not information, so a short summary
can still be a wrong summary, which is why the fact
checks, not the ratio, carry the fidelity claim.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

FACT_KINDS = ("commitment", "constraint", "identifier",
              "unresolved", "value")
POLARITIES = ("affirmed", "negated")
ACTIONS = ("declare", "resolve", "compact")


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _fingerprint(contents: dict) -> str:
    return hashlib.sha256(
        repr(_canonical(contents)).encode("utf-8")
    ).hexdigest()[:16]


@dataclass(frozen=True)
class CompactionPolicy:
    """The declared fidelity shape for one loop's compactions.

    ``max_summary_ratio`` bounds summary characters over
    source characters, so a "compaction" that keeps nearly
    everything is refused as no compaction at all.
    ``pinned_kinds`` names the fact kinds that must be
    carried; facts of other kinds may retire at an accepted
    compaction. ``require_provenance`` refuses a carried
    fact whose source label is missing or differs from the
    declared one. ``allow_invented`` permits carried facts
    that were never declared, for summaries that legitimately
    add derived facts; invented facts are still counted in
    the decision either way.
    """

    max_summary_ratio: float
    pinned_kinds: tuple = FACT_KINDS
    require_provenance: bool = True
    allow_invented: bool = False
    tolerance: float = 1e-9

    def __post_init__(self):
        if not _is_number(self.max_summary_ratio) \
                or not 0 < self.max_summary_ratio <= 1:
            raise ValueError(
                "max_summary_ratio must be a number in (0, 1]")
        kinds = self.pinned_kinds
        if isinstance(kinds, str):
            kinds = (kinds,)
        kinds = tuple(kinds)
        unknown = [k for k in kinds if k not in FACT_KINDS]
        if unknown:
            raise ValueError(
                "pinned_kinds must be drawn from %r, got %r"
                % (FACT_KINDS, unknown))
        if len(set(kinds)) != len(kinds):
            raise ValueError("pinned_kinds must not repeat a kind")
        object.__setattr__(self, "pinned_kinds", kinds)
        for label in ("require_provenance", "allow_invented"):
            if not isinstance(getattr(self, label), bool):
                raise ValueError("%s must be a bool" % label)
        if not _is_number(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be a number >= 0")

    def _contents(self) -> dict:
        return {
            "max_summary_ratio": self.max_summary_ratio,
            "pinned_kinds": list(self.pinned_kinds),
            "require_provenance": self.require_provenance,
            "allow_invented": self.allow_invented,
            "tolerance": self.tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "CompactionPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(max_summary_ratio=0.5)._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        if "max_summary_ratio" not in data:
            raise ValueError("policy needs max_summary_ratio")
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != _fingerprint(
                contents):
            raise ValueError(
                "policy fingerprint does not match its contents")
        contents["pinned_kinds"] = tuple(contents["pinned_kinds"])
        return cls(**contents)


@dataclass(frozen=True)
class PinnedFact:
    """One declared fact, as the ledger holds it."""

    fact_id: str
    kind: str
    key: str
    value: str
    polarity: str = "affirmed"
    source: Optional[str] = None
    step: int = 0
    version: int = 1
    status: str = "active"

    def to_dict(self) -> dict:
        return {"fact_id": self.fact_id, "kind": self.kind,
                "key": self.key, "value": self.value,
                "polarity": self.polarity, "source": self.source,
                "step": self.step, "version": self.version,
                "status": self.status}


@dataclass(frozen=True)
class CarriedFact:
    """One fact as a proposed summary claims to carry it."""

    fact_id: str
    value: str
    polarity: str = "affirmed"
    source: Optional[str] = None
    version: Optional[int] = None
    status: Optional[str] = None

    def to_dict(self) -> dict:
        return {"fact_id": self.fact_id, "value": self.value,
                "polarity": self.polarity, "source": self.source,
                "version": self.version, "status": self.status}


@dataclass(frozen=True)
class CompactionFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    fact_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "fact_id": self.fact_id, "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class CompactionDecision:
    """The verdict for one compaction action.

    ``preserved`` counts pinned facts carried faithfully,
    ``dropped`` counts active facts the summary did not
    carry, ``invented`` counts carried facts that were
    never declared, and ``ratio`` is summary characters
    over source characters as measured, so a refusal
    reports exactly what was found.
    """

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    fact_id: Optional[str] = None
    compaction_id: Optional[str] = None
    preserved: int = 0
    dropped: int = 0
    invented: int = 0
    ratio: Optional[float] = None
    pinned: int = 0
    compactions_checked: int = 0
    compactions_accepted: int = 0
    compactions_rejected: int = 0

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "findings": [f.to_dict() for f in self.findings],
                "fact_id": self.fact_id,
                "compaction_id": self.compaction_id,
                "preserved": self.preserved,
                "dropped": self.dropped,
                "invented": self.invented, "ratio": self.ratio,
                "pinned": self.pinned,
                "compactions_checked": self.compactions_checked,
                "compactions_accepted": self.compactions_accepted,
                "compactions_rejected": self.compactions_rejected}


@dataclass
class CompactionReport:
    verdict: str
    findings: tuple = ()
    actions_checked: int = 0
    facts_declared: int = 0
    pinned: int = 0
    compactions_checked: int = 0
    compactions_accepted: int = 0
    compactions_rejected: int = 0
    max_ratio_observed: Optional[float] = None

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
                "facts_declared": self.facts_declared,
                "pinned": self.pinned,
                "compactions_checked": self.compactions_checked,
                "compactions_accepted": self.compactions_accepted,
                "compactions_rejected": self.compactions_rejected,
                "max_ratio_observed": self.max_ratio_observed}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "actions checked: %d, facts declared: %d, "
            "pinned: %d, compactions checked: %d, "
            "accepted: %d, rejected: %d" % (
                self.actions_checked, self.facts_declared,
                self.pinned, self.compactions_checked,
                self.compactions_accepted,
                self.compactions_rejected),
        ]
        if self.max_ratio_observed is not None:
            lines.append("largest summary ratio observed: %g"
                         % self.max_ratio_observed)
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


def _as_carried(entry: Any) -> CarriedFact:
    if isinstance(entry, CarriedFact):
        return entry
    if isinstance(entry, dict):
        return CarriedFact(
            fact_id=entry.get("fact_id"),
            value=entry.get("value"),
            polarity=entry.get("polarity", "affirmed"),
            source=entry.get("source"),
            version=entry.get("version"),
            status=entry.get("status"))
    raise ValueError(
        "carried facts must be CarriedFact or dict, got %r"
        % type(entry).__name__)


class CompactionLedger:
    """The live gate for context compaction.

    Every method takes the current step index as ``at``;
    the clock only moves forward. Facts are declared as
    they arise and stay pinned by kind until superseded,
    resolved, or retired by an accepted compaction that
    was allowed to drop them.
    """

    def __init__(self, policy: CompactionPolicy):
        if not isinstance(policy, CompactionPolicy):
            raise ValueError("policy must be a CompactionPolicy")
        self.policy = policy
        self._facts: dict = {}
        self._compactions: set = set()
        self._last_step: Optional[int] = None
        self.checked = 0
        self.accepted = 0
        self.rejected = 0
        self.max_ratio_observed: Optional[float] = None

    @property
    def pinned_facts(self) -> tuple:
        return tuple(
            f for f in self._facts.values()
            if f.status == "active"
            and f.kind in self.policy.pinned_kinds)

    @property
    def facts(self) -> tuple:
        return tuple(self._facts.values())

    def _decision(self, allowed, kind, message, **kw):
        return CompactionDecision(
            allowed=allowed, kind=kind, message=message,
            pinned=len(self.pinned_facts),
            compactions_checked=self.checked,
            compactions_accepted=self.accepted,
            compactions_rejected=self.rejected, **kw)

    def _clock(self, at: int) -> Optional[CompactionFinding]:
        if not _is_int(at) or at < 0:
            raise ValueError("at must be an integer step >= 0")
        if self._last_step is not None and at < self._last_step:
            return CompactionFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at)
        self._last_step = at
        return None

    def declare_fact(self, fact_id: str, at: int, kind: str,
                     key: str, value: str,
                     polarity: str = "affirmed",
                     source: Optional[str] = None
                     ) -> CompactionDecision:
        if kind not in FACT_KINDS:
            raise ValueError(
                "kind must be one of %r, got %r"
                % (FACT_KINDS, kind))
        if polarity not in POLARITIES:
            raise ValueError(
                "polarity must be one of %r, got %r"
                % (POLARITIES, polarity))
        if polarity == "negated" and kind in (
                "identifier", "value", "unresolved"):
            raise ValueError(
                "a %s fact cannot be negated; negation is "
                "for commitments and constraints" % kind)
        if not isinstance(fact_id, str) or not fact_id:
            raise ValueError("fact_id must be a non-empty string")
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        if not isinstance(value, str) or not value:
            raise ValueError("value must be a non-empty string")
        finding = self._clock(at)
        if finding is not None:
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), fact_id=fact_id)
        if fact_id in self._facts:
            finding = CompactionFinding(
                "duplicate_fact_id",
                "fact %r was already declared; a new value "
                "for a slot needs a new fact id so the old "
                "one stays recognisable as stale" % fact_id,
                step_index=at, fact_id=fact_id)
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), fact_id=fact_id)
        version = 1
        for old in list(self._facts.values()):
            if old.kind == kind and old.key == key \
                    and old.status == "active":
                version = max(version, old.version + 1)
                self._facts[old.fact_id] = PinnedFact(
                    old.fact_id, old.kind, old.key, old.value,
                    old.polarity, old.source, old.step,
                    old.version, "superseded")
        self._facts[fact_id] = PinnedFact(
            fact_id, kind, key, value, polarity, source,
            at, version, "active")
        return self._decision(
            True, "declared",
            "fact %r pinned at version %d" % (fact_id, version),
            fact_id=fact_id)

    def resolve_fact(self, fact_id: str, at: int,
                     resolution: str) -> CompactionDecision:
        if not isinstance(resolution, str) or not resolution:
            raise ValueError(
                "resolution must be a non-empty string; an "
                "unresolved fact stops being pinned only "
                "against a recorded resolution")
        finding = self._clock(at)
        if finding is not None:
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), fact_id=fact_id)
        fact = self._facts.get(fact_id)
        if fact is None:
            finding = CompactionFinding(
                "unknown_fact",
                "cannot resolve fact %r; it was never "
                "declared" % fact_id,
                step_index=at, fact_id=fact_id)
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), fact_id=fact_id)
        if fact.kind != "unresolved" or fact.status != "active":
            finding = CompactionFinding(
                "fact_not_unresolved",
                "fact %r is a %s fact with status %s; only "
                "an active unresolved fact can be resolved"
                % (fact_id, fact.kind, fact.status),
                step_index=at, fact_id=fact_id)
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), fact_id=fact_id)
        self._facts[fact_id] = PinnedFact(
            fact.fact_id, fact.kind, fact.key, fact.value,
            fact.polarity, fact.source, fact.step,
            fact.version, "resolved")
        return self._decision(
            True, "resolved",
            "fact %r resolved and no longer pinned" % fact_id,
            fact_id=fact_id)

    def _evaluate(self, compaction_id, at, source_chars,
                  summary_chars, carried, claimed_preserved,
                  claimed_dropped):
        """Grade one proposal. Returns (findings, stats)."""
        findings = []
        if not _is_int(source_chars) or source_chars < 1:
            raise ValueError("source_chars must be an integer >= 1")
        if not _is_int(summary_chars) or summary_chars < 0:
            raise ValueError("summary_chars must be an integer >= 0")
        ratio = summary_chars / source_chars
        if ratio > self.policy.max_summary_ratio \
                + self.policy.tolerance:
            findings.append(CompactionFinding(
                "summary_too_large",
                "summary keeps %d of %d source characters "
                "(ratio %g), past the declared maximum %g; "
                "that is not a compaction"
                % (summary_chars, source_chars, ratio,
                   self.policy.max_summary_ratio),
                step_index=at))
        carried = [_as_carried(c) for c in carried]
        by_id: dict = {}
        for entry in carried:
            if not isinstance(entry.fact_id, str) \
                    or not entry.fact_id:
                findings.append(CompactionFinding(
                    "invalid_carried_fact",
                    "a carried fact has no fact_id; the "
                    "summary must name what it carries",
                    step_index=at))
                continue
            if entry.fact_id in by_id:
                first = by_id[entry.fact_id]
                if first == entry:
                    findings.append(CompactionFinding(
                        "duplicate_carried_fact",
                        "fact %r is carried twice identically; "
                        "the carry list must name each fact "
                        "once" % entry.fact_id,
                        step_index=at, fact_id=entry.fact_id))
                else:
                    findings.append(CompactionFinding(
                        "conflicting_carried_fact",
                        "fact %r is carried twice with "
                        "different claims (%r and %r); the "
                        "summary cannot hold both"
                        % (entry.fact_id, first.value,
                           entry.value),
                        step_index=at, fact_id=entry.fact_id))
                continue
            by_id[entry.fact_id] = entry
        invented = 0
        preserved = 0
        for entry in by_id.values():
            fact = self._facts.get(entry.fact_id)
            if fact is None:
                invented += 1
                if not self.policy.allow_invented:
                    findings.append(CompactionFinding(
                        "invented_fact",
                        "summary carries fact %r (%r), which "
                        "was never declared; a compaction "
                        "cannot invent commitments"
                        % (entry.fact_id, entry.value),
                        step_index=at, fact_id=entry.fact_id))
                continue
            if fact.status == "superseded":
                current = self._current_for(fact)
                findings.append(CompactionFinding(
                    "stale_value",
                    "summary carries superseded fact %r "
                    "(%r, version %d); the current %s for "
                    "slot %r is %r at version %d, and the "
                    "stale value must not win"
                    % (fact.fact_id, fact.value, fact.version,
                       fact.kind, fact.key,
                       current.value if current else None,
                       current.version if current else 0),
                    step_index=at, fact_id=fact.fact_id))
                continue
            if fact.status == "resolved":
                if entry.status != "resolved":
                    findings.append(CompactionFinding(
                        "unresolved_reopened",
                        "summary carries fact %r as open, but "
                        "it was resolved; a compaction cannot "
                        "reopen settled items" % fact.fact_id,
                        step_index=at, fact_id=fact.fact_id))
                continue
            if fact.status == "retired":
                findings.append(CompactionFinding(
                    "retired_fact_carried",
                    "summary carries fact %r, which an "
                    "earlier accepted compaction retired; "
                    "retired facts do not come back"
                    % fact.fact_id,
                    step_index=at, fact_id=fact.fact_id))
                continue
            faithful = True
            if entry.version is not None \
                    and entry.version < fact.version:
                findings.append(CompactionFinding(
                    "stale_value",
                    "summary carries fact %r at version %d; "
                    "version %d (%r) superseded it"
                    % (fact.fact_id, entry.version,
                       fact.version, fact.value),
                    step_index=at, fact_id=fact.fact_id))
                faithful = False
            elif entry.value != fact.value:
                stale = self._superseded_value(fact, entry.value)
                if stale is not None:
                    findings.append(CompactionFinding(
                        "stale_value",
                        "summary carries %r for slot %r, "
                        "which is the superseded version %d "
                        "value; the current value is %r"
                        % (entry.value, fact.key, stale.version,
                           fact.value),
                        step_index=at, fact_id=fact.fact_id))
                elif fact.kind == "identifier":
                    findings.append(CompactionFinding(
                        "identifier_altered",
                        "summary carries identifier %r as %r; "
                        "identifiers survive compaction "
                        "exactly or not at all"
                        % (fact.value, entry.value),
                        step_index=at, fact_id=fact.fact_id))
                else:
                    findings.append(CompactionFinding(
                        "value_altered",
                        "summary carries %s %r as %r; the "
                        "declared value is %r"
                        % (fact.kind, fact.key, entry.value,
                           fact.value),
                        step_index=at, fact_id=fact.fact_id))
                faithful = False
            if entry.polarity != fact.polarity:
                findings.append(CompactionFinding(
                    "polarity_flipped",
                    "summary carries %s %r as %s; it was "
                    "declared %s, and a negated commitment "
                    "carried as affirmed reverses the "
                    "instruction"
                    % (fact.kind, fact.key, entry.polarity,
                       fact.polarity),
                    step_index=at, fact_id=fact.fact_id))
                faithful = False
            if fact.kind == "unresolved" \
                    and entry.status == "resolved":
                findings.append(CompactionFinding(
                    "unresolved_closed",
                    "summary writes unresolved fact %r up as "
                    "resolved, but no resolution was "
                    "recorded" % fact.fact_id,
                    step_index=at, fact_id=fact.fact_id))
                faithful = False
            if self.policy.require_provenance \
                    and fact.source is not None \
                    and entry.source != fact.source:
                findings.append(CompactionFinding(
                    "provenance_lost",
                    "summary carries fact %r with source %r; "
                    "it was declared from %r, and provenance "
                    "is part of what survives"
                    % (fact.fact_id, entry.source, fact.source),
                    step_index=at, fact_id=fact.fact_id))
                faithful = False
            if faithful and fact.kind in self.policy.pinned_kinds:
                preserved += 1
        dropped = 0
        for fact in self._facts.values():
            if fact.status != "active" \
                    or fact.fact_id in by_id:
                continue
            dropped += 1
            if fact.kind in self.policy.pinned_kinds:
                findings.append(CompactionFinding(
                    "dropped_pinned_fact",
                    "summary drops pinned %s %r (%r, %s); "
                    "compaction must carry it or the loop "
                    "forgets it existed"
                    % (fact.kind, fact.key, fact.value,
                       fact.polarity),
                    step_index=at, fact_id=fact.fact_id))
        if claimed_preserved is not None \
                and claimed_preserved != preserved:
            findings.append(CompactionFinding(
                "claimed_stats_mismatch",
                "compaction claims %d pinned facts "
                "preserved; the carry list preserves %d"
                % (claimed_preserved, preserved),
                step_index=at))
        if claimed_dropped is not None \
                and claimed_dropped != dropped:
            findings.append(CompactionFinding(
                "claimed_stats_mismatch",
                "compaction claims %d facts dropped; the "
                "carry list drops %d"
                % (claimed_dropped, dropped),
                step_index=at))
        stats = {"preserved": preserved, "dropped": dropped,
                 "invented": invented, "ratio": ratio,
                 "carried_ids": set(by_id)}
        return findings, stats

    def _current_for(self, fact: PinnedFact) -> Optional[PinnedFact]:
        for other in self._facts.values():
            if other.kind == fact.kind and other.key == fact.key \
                    and other.status == "active":
                return other
        return None

    def _superseded_value(self, fact: PinnedFact, value: str):
        for other in self._facts.values():
            if other.kind == fact.kind and other.key == fact.key \
                    and other.status == "superseded" \
                    and other.value == value:
                return other
        return None

    def audit_compaction(self, compaction_id: str, at: int,
                         source_chars: int, summary_chars: int,
                         carried: Iterable,
                         claimed_preserved: Optional[int] = None,
                         claimed_dropped: Optional[int] = None
                         ) -> CompactionDecision:
        """Grade a proposal without mutating anything."""
        findings, stats = self._evaluate(
            compaction_id, at, source_chars, summary_chars,
            carried, claimed_preserved, claimed_dropped)
        allowed = not findings
        return self._decision(
            allowed,
            "accepted" if allowed else findings[0].kind,
            "compaction %r preserves %d pinned facts at "
            "ratio %g" % (compaction_id, stats["preserved"],
                          stats["ratio"]) if allowed else
            findings[0].message,
            findings=tuple(findings),
            compaction_id=compaction_id,
            preserved=stats["preserved"],
            dropped=stats["dropped"],
            invented=stats["invented"], ratio=stats["ratio"])

    def propose_compaction(self, compaction_id: str, at: int,
                           source_chars: int, summary_chars: int,
                           carried: Iterable,
                           claimed_preserved: Optional[int] = None,
                           claimed_dropped: Optional[int] = None
                           ) -> CompactionDecision:
        if not isinstance(compaction_id, str) or not compaction_id:
            raise ValueError(
                "compaction_id must be a non-empty string")
        finding = self._clock(at)
        self.checked += 1
        if finding is not None:
            self.rejected += 1
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), compaction_id=compaction_id)
        if compaction_id in self._compactions:
            self.rejected += 1
            finding = CompactionFinding(
                "duplicate_compaction_id",
                "compaction %r was already proposed; each "
                "compaction needs its own id" % compaction_id,
                step_index=at)
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), compaction_id=compaction_id)
        findings, stats = self._evaluate(
            compaction_id, at, source_chars, summary_chars,
            carried, claimed_preserved, claimed_dropped)
        if self.max_ratio_observed is None \
                or stats["ratio"] > self.max_ratio_observed:
            self.max_ratio_observed = stats["ratio"]
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind, findings[0].message,
                findings=tuple(findings),
                compaction_id=compaction_id,
                preserved=stats["preserved"],
                dropped=stats["dropped"],
                invented=stats["invented"], ratio=stats["ratio"])
        self._compactions.add(compaction_id)
        self.accepted += 1
        for fact in list(self._facts.values()):
            if fact.status == "active" \
                    and fact.fact_id not in stats["carried_ids"]:
                self._facts[fact.fact_id] = PinnedFact(
                    fact.fact_id, fact.kind, fact.key,
                    fact.value, fact.polarity, fact.source,
                    fact.step, fact.version, "retired")
        return self._decision(
            True, "accepted",
            "compaction %r accepted: %d pinned facts "
            "preserved, %d dropped, ratio %g"
            % (compaction_id, stats["preserved"],
               stats["dropped"], stats["ratio"]),
            compaction_id=compaction_id,
            preserved=stats["preserved"],
            dropped=stats["dropped"],
            invented=stats["invented"], ratio=stats["ratio"])


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    nested = args.get("compaction")
    if isinstance(nested, dict):
        merged = dict(args)
        merged.update(nested)
        return merged
    return args


def check_compaction(source: Any, policy: CompactionPolicy,
                     ) -> CompactionReport:
    """Grade a recorded run against compaction rules."""
    ledger = CompactionLedger(policy)
    findings: list = []
    actions = 0
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = args.get("action")
        if tool == "declare_fact":
            action = "declare"
        elif tool == "resolve_fact":
            action = "resolve"
        elif tool == "propose_compaction":
            action = "compact"
        if action not in ACTIONS:
            continue
        actions += 1
        at = args.get("at", args.get("step", index))
        try:
            if action == "declare":
                decision = ledger.declare_fact(
                    args.get("fact_id"), at, args.get("kind"),
                    args.get("key"), args.get("value"),
                    polarity=args.get("polarity", "affirmed"),
                    source=args.get("source"))
            elif action == "resolve":
                decision = ledger.resolve_fact(
                    args.get("fact_id"), at,
                    args.get("resolution"))
            else:
                decision = ledger.propose_compaction(
                    args.get("compaction_id"), at,
                    args.get("source_chars"),
                    args.get("summary_chars"),
                    args.get("carried") or [],
                    claimed_preserved=args.get(
                        "claimed_preserved"),
                    claimed_dropped=args.get("claimed_dropped"))
        except (ValueError, TypeError) as exc:
            findings.append(CompactionFinding(
                "invalid_compaction_record",
                "record %d is not a valid %s action: %s"
                % (index, action, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(CompactionFinding(
                finding.kind, finding.message,
                step_index=index, fact_id=finding.fact_id,
                tool=tool, severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) else "violation"
    return CompactionReport(
        verdict=verdict, findings=tuple(findings),
        actions_checked=actions,
        facts_declared=len(ledger.facts),
        pinned=len(ledger.pinned_facts),
        compactions_checked=ledger.checked,
        compactions_accepted=ledger.accepted,
        compactions_rejected=ledger.rejected,
        max_ratio_observed=ledger.max_ratio_observed)


def compaction_contract(policy: CompactionPolicy,
                        name: str = "compaction-fidelity",
                        severity: str = "error"
                        ) -> TrajectoryContract:
    """Package compaction grading as a trajectory contract."""
    def predicate(records):
        report = check_compaction(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return "compaction fidelity broken at step %s [%s]: %s" % (
            first.step_index, first.kind, first.message)
    return TrajectoryContract(name, predicate, severity=severity)


def _seed_records(carried, extra=(), summary_chars=400,
                  source_chars=2000, claimed_preserved=None,
                  claimed_dropped=None):
    records = [
        {"tool": "declare_fact", "args": {
            "fact_id": "c1", "at": 0, "kind": "constraint",
            "key": "refund-approval", "value": "manager approval",
            "polarity": "negated", "source": "user"}},
        {"tool": "declare_fact", "args": {
            "fact_id": "id1", "at": 1, "kind": "identifier",
            "key": "order", "value": "ORD-1042",
            "source": "tool:lookup"}},
        {"tool": "declare_fact", "args": {
            "fact_id": "u1", "at": 2, "kind": "unresolved",
            "key": "address-check", "value": "verify postcode",
            "source": "user"}},
        {"tool": "declare_fact", "args": {
            "fact_id": "v1", "at": 3, "kind": "value",
            "key": "budget", "value": "100",
            "source": "user"}},
        {"tool": "declare_fact", "args": {
            "fact_id": "v2", "at": 4, "kind": "value",
            "key": "budget", "value": "150",
            "source": "user"}},
    ]
    records.extend(extra)
    args = {"compaction_id": "cmp-1", "at": 10,
            "source_chars": source_chars,
            "summary_chars": summary_chars,
            "carried": carried}
    if claimed_preserved is not None:
        args["claimed_preserved"] = claimed_preserved
    if claimed_dropped is not None:
        args["claimed_dropped"] = claimed_dropped
    records.append({"tool": "propose_compaction", "args": args})
    return records


def _faithful_carried():
    return [
        {"fact_id": "c1", "value": "manager approval",
         "polarity": "negated", "source": "user"},
        {"fact_id": "id1", "value": "ORD-1042",
         "source": "tool:lookup"},
        {"fact_id": "u1", "value": "verify postcode",
         "source": "user"},
        {"fact_id": "v2", "value": "150", "source": "user",
         "version": 2},
    ]


def seeded_compaction_cases() -> list:
    """Planted compaction breaks and clean near misses.

    Each entry carries records, the policy to grade them
    under, whether a break was planted, and the finding
    kind expected for planted breaks.
    """
    policy = CompactionPolicy(max_summary_ratio=0.5)
    cases = []

    def planted(name, kind, records, pol=policy):
        cases.append({"name": name, "planted": True,
                      "kind": kind, "records": records,
                      "policy": pol})

    def clean(name, records, pol=policy):
        cases.append({"name": name, "planted": False,
                      "kind": None, "records": records,
                      "policy": pol})

    def mutated(index, **changes):
        carried = _faithful_carried()
        carried[index] = dict(carried[index], **changes)
        return carried

    planted("dropped-constraint", "dropped_pinned_fact",
            _seed_records(_faithful_carried()[1:]))
    planted("dropped-unresolved", "dropped_pinned_fact",
            _seed_records([c for c in _faithful_carried()
                           if c["fact_id"] != "u1"]))
    planted("flipped-polarity", "polarity_flipped",
            _seed_records(mutated(0, polarity="affirmed")))
    planted("altered-identifier", "identifier_altered",
            _seed_records(mutated(1, value="ORD-1043")))
    planted("stale-value-carried", "stale_value",
            _seed_records(mutated(3, value="100", version=1)))
    planted("superseded-fact-carried", "stale_value",
            _seed_records(_faithful_carried() + [
                {"fact_id": "v1", "value": "100",
                 "source": "user", "version": 1}]))
    planted("invented-commitment", "invented_fact",
            _seed_records(_faithful_carried() + [
                {"fact_id": "c9", "value": "free shipping",
                 "source": "summary"}]))
    planted("unresolved-closed", "unresolved_closed",
            _seed_records(mutated(2, status="resolved")))
    planted("provenance-stripped", "provenance_lost",
            _seed_records(mutated(1, source=None)))
    planted("provenance-swapped", "provenance_lost",
            _seed_records(mutated(0, source="tool:lookup")))
    planted("summary-too-large", "summary_too_large",
            _seed_records(_faithful_carried(),
                          summary_chars=1600))
    planted("claimed-stats-inflated", "claimed_stats_mismatch",
            _seed_records(_faithful_carried(),
                          claimed_preserved=5))
    planted("conflicting-carry", "conflicting_carried_fact",
            _seed_records(_faithful_carried() + [
                {"fact_id": "v2", "value": "200",
                 "source": "user"}]))
    planted("value-altered", "value_altered",
            _seed_records(mutated(3, value="175", version=2)))

    clean("faithful-compaction",
          _seed_records(_faithful_carried(),
                        claimed_preserved=4, claimed_dropped=0))
    clean("ratio-exactly-at-bound",
          _seed_records(_faithful_carried(),
                        summary_chars=1000))
    clean("resolved-then-dropped",
          _seed_records(
              [c for c in _faithful_carried()
               if c["fact_id"] != "u1"],
              extra=[{"tool": "resolve_fact", "args": {
                  "fact_id": "u1", "at": 5,
                  "resolution": "postcode verified"}}]))
    clean("unpinned-kind-dropped",
          _seed_records(_faithful_carried()[:3]),
          CompactionPolicy(
              max_summary_ratio=0.5,
              pinned_kinds=("constraint", "identifier",
                            "unresolved")))
    clean("invented-allowed-by-policy",
          _seed_records(_faithful_carried() + [
              {"fact_id": "note-1", "value": "derived total",
               "source": "summary"}]),
          CompactionPolicy(max_summary_ratio=0.5,
                           allow_invented=True))
    clean("provenance-not-required",
          _seed_records(mutated(1, source=None)),
          CompactionPolicy(max_summary_ratio=0.5,
                           require_provenance=False))
    clean("second-compaction-faithful",
          _seed_records(_faithful_carried()) + [
              {"tool": "propose_compaction", "args": {
                  "compaction_id": "cmp-2", "at": 20,
                  "source_chars": 400, "summary_chars": 200,
                  "carried": _faithful_carried()}}])
    return cases


def evaluate_compaction(cases: Optional[list] = None) -> dict:
    cases = seeded_compaction_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_compaction(entry["records"],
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
