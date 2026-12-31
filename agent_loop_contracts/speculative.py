"""Speculative decoding contracts.

Speculative decoding lets a small draft model propose a
run of tokens that a larger target model verifies in one
forward pass. The target accepts a prefix of the draft,
rejects the first token it disagrees with, and emits one
correction token in its place, or one bonus token when
the whole draft is accepted. Done correctly the output
matches what the target would have produced on its own,
only faster. Done incorrectly it quietly becomes a
different sampler: tokens after the first rejection leak
into the output because the emitted run was copied from
the draft instead of truncated at the rejection, the
accepted prefix is altered on its way out, the KV cache
keeps entries for rejected tokens so later positions
attend to text that was never emitted, a bonus token is
claimed on a round where the draft was partly rejected,
or the acceptance rate and tokens per target forward in
the serving report are computed from the draft length
instead of the accepted count. A draft or target model
swapped mid deployment, or a temperature that drifts
from the declared sampling settings, changes the output
distribution while the speedup claim stays the same.

The mechanism here is a per round verification record
checked against a declared policy. A policy declares the
longest draft run allowed, and optionally pins the draft
and target model versions, the temperature and top p,
the vocabulary size, and the end of sequence token. A
round records the draft tokens, how many were accepted,
the tokens actually emitted, and the KV cache length
before verification. The emitted run must start with
exactly the accepted draft prefix and carry exactly one
further token, the correction after a rejection or the
bonus after a full accept, unless the sequence finished
on the accepted prefix itself. Under greedy decoding the
correction token cannot equal the rejected draft token,
because a target whose top choice matched the draft
would have accepted it; under sampling it may, and the
rule follows the declared temperature. The retained KV
length after verification must be the length before plus
the accepted count, so rejected suffix entries are
rolled back, and the next round on the same sequence
must start from the length before plus the emitted
count, once the correction or bonus token has been
processed. Claimed acceptance rates and tokens per
target forward are recomputed from the recorded counts
and refused when they disagree.

``SpeculativePolicy`` declares the shape. The maximum
draft length is required, because an acceptance rate is
meaningless without the run length its owner chose.
Version pins, sampling settings, vocabulary size, end of
sequence token, and a cumulative acceptance rate floor
are declared switches, and what the policy does not
declare is not judged: with no version pins declared, a
round naming any versions passes, and with no floor
declared, a slow draft is reported in the totals rather
than refused. Policies serialise with ``to_dict`` and
``from_dict``, unknown fields rejected, fingerprint
verified against contents.

``SpeculativeLedger`` is the live gate. ``verify_round``
checks one round and either accepts it, advancing the
sequence KV expectation and the running totals, or
refuses it naming every break found. ``audit_round``
runs the same check without mutating anything. Refusals
mutate nothing except the checked and rejected counters
a refusal is supposed to move, and the step clock only
moves forward.

``check_speculative`` grades a recorded run, trace, or
record list after the fact. Records name
``speculative_round``, or carry an ``action`` of round in
``args``, nested under ``args["speculative"]`` or flat.
Findings name the failure, and ``speculative_contract``
packages the grading as a trajectory contract.

Honest limits. These contracts grade recorded token ids
and counts, not logits. A round whose accepted prefix,
emitted run, and KV lengths are internally consistent
passes even if the target model never actually verified
the draft, because nothing here can see the verification
itself. The greedy correction rule assumes the recorded
temperature is the temperature that ran. The acceptance
rate floor is a serving health bound, not a correctness
proof: a draft can clear the floor while being wrong in
ways only target logits would show, and a correct draft
on hard prompts can fall below it. Tree shaped drafts,
where several candidate continuations are verified at
once, are out of scope; one linear draft run per round
is the shape checked here. Nothing here measures wall
clock speedup, which depends on hardware, batching, and
draft cost that a token record cannot show. Tokens per
target forward is the derivable part of a speedup claim,
and it is checked as arithmetic, not as latency.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of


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
class SpeculativePolicy:
    """The declared speculative decoding shape.

    ``max_draft_tokens`` bounds one draft run.
    ``draft_version`` and ``target_version``, when
    declared, pin the model versions every round must
    name. ``temperature`` and ``top_p``, when declared,
    pin the sampling settings every round must claim;
    a declared temperature of zero also enables the
    greedy correction rule. ``vocab_size`` bounds token
    ids to ``0 <= id < vocab_size``. ``eos_token`` makes
    the end of sequence token legal only as the last
    emitted token of a finished sequence.
    ``min_acceptance_rate``, when declared, refuses a
    round once at least ``min_draft_tokens_for_rate``
    draft tokens have been proposed in total and the
    cumulative accepted share sits below the floor.
    ``claim_tolerance`` is how far a claimed rate may
    sit from the recomputed rate before it is refused.
    """

    max_draft_tokens: int
    draft_version: Optional[str] = None
    target_version: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    vocab_size: Optional[int] = None
    eos_token: Optional[int] = None
    min_acceptance_rate: Optional[float] = None
    min_draft_tokens_for_rate: int = 20
    claim_tolerance: float = 1e-6

    def __post_init__(self):
        if not _is_int(self.max_draft_tokens) \
                or self.max_draft_tokens < 1:
            raise ValueError(
                "max_draft_tokens must be an integer >= 1")
        for label in ("draft_version", "target_version"):
            value = getattr(self, label)
            if value is not None and (
                    not isinstance(value, str) or not value):
                raise ValueError(
                    "%s must be a non-empty string or None"
                    % label)
        if self.temperature is not None and (
                not _is_number(self.temperature)
                or self.temperature < 0):
            raise ValueError(
                "temperature must be a number >= 0 or None")
        if self.top_p is not None and (
                not _is_number(self.top_p)
                or not 0 < self.top_p <= 1):
            raise ValueError(
                "top_p must be a number in (0, 1] or None")
        if self.vocab_size is not None and (
                not _is_int(self.vocab_size)
                or self.vocab_size < 1):
            raise ValueError(
                "vocab_size must be an integer >= 1 or None")
        if self.eos_token is not None:
            if not _is_int(self.eos_token) \
                    or self.eos_token < 0:
                raise ValueError(
                    "eos_token must be an integer >= 0 or None")
            if self.vocab_size is not None \
                    and self.eos_token >= self.vocab_size:
                raise ValueError(
                    "eos_token must sit inside vocab_size")
        if self.min_acceptance_rate is not None and (
                not _is_number(self.min_acceptance_rate)
                or not 0 <= self.min_acceptance_rate <= 1):
            raise ValueError(
                "min_acceptance_rate must be a number in "
                "[0, 1] or None")
        if not _is_int(self.min_draft_tokens_for_rate) \
                or self.min_draft_tokens_for_rate < 1:
            raise ValueError(
                "min_draft_tokens_for_rate must be an "
                "integer >= 1")
        if not _is_number(self.claim_tolerance) \
                or self.claim_tolerance < 0:
            raise ValueError(
                "claim_tolerance must be a number >= 0")

    def _contents(self) -> dict:
        return {
            "max_draft_tokens": self.max_draft_tokens,
            "draft_version": self.draft_version,
            "target_version": self.target_version,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "vocab_size": self.vocab_size,
            "eos_token": self.eos_token,
            "min_acceptance_rate": self.min_acceptance_rate,
            "min_draft_tokens_for_rate":
                self.min_draft_tokens_for_rate,
            "claim_tolerance": self.claim_tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "SpeculativePolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(max_draft_tokens=1)._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        if "max_draft_tokens" not in data:
            raise ValueError("policy needs max_draft_tokens")
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != \
                _fingerprint(contents):
            raise ValueError(
                "policy fingerprint does not match its "
                "contents")
        return cls(**contents)


@dataclass(frozen=True)
class SpeculativeFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    round_id: Optional[str] = None
    sequence_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "round_id": self.round_id,
                "sequence_id": self.sequence_id,
                "tool": self.tool, "severity": self.severity}


@dataclass(frozen=True)
class SpeculativeDecision:
    """The verdict for one verification round.

    ``proposed``, ``accepted``, and ``emitted`` count
    this round, ``acceptance_rate`` is accepted over
    proposed for this round (``None`` on an empty draft),
    ``tokens_per_target_forward`` is emitted over target
    forwards, and the totals carry the running sums over
    accepted rounds so a refusal reports exactly where
    the ledger stands.
    """

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    round_id: Optional[str] = None
    sequence_id: Optional[str] = None
    proposed: int = 0
    accepted: int = 0
    emitted: int = 0
    acceptance_rate: Optional[float] = None
    tokens_per_target_forward: Optional[float] = None
    kv_retained_length: Optional[int] = None
    rounds_checked: int = 0
    rounds_accepted: int = 0
    rounds_rejected: int = 0
    total_proposed: int = 0
    total_accepted: int = 0
    total_emitted: int = 0
    cumulative_acceptance_rate: Optional[float] = None

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "findings": [f.to_dict() for f in self.findings],
                "round_id": self.round_id,
                "sequence_id": self.sequence_id,
                "proposed": self.proposed,
                "accepted": self.accepted,
                "emitted": self.emitted,
                "acceptance_rate": self.acceptance_rate,
                "tokens_per_target_forward":
                    self.tokens_per_target_forward,
                "kv_retained_length": self.kv_retained_length,
                "rounds_checked": self.rounds_checked,
                "rounds_accepted": self.rounds_accepted,
                "rounds_rejected": self.rounds_rejected,
                "total_proposed": self.total_proposed,
                "total_accepted": self.total_accepted,
                "total_emitted": self.total_emitted,
                "cumulative_acceptance_rate":
                    self.cumulative_acceptance_rate}


@dataclass
class SpeculativeReport:
    verdict: str
    findings: tuple = ()
    rounds_checked: int = 0
    rounds_accepted: int = 0
    rounds_rejected: int = 0
    total_proposed: int = 0
    total_accepted: int = 0
    total_emitted: int = 0
    cumulative_acceptance_rate: Optional[float] = None

    @property
    def ok(self) -> bool:
        return self.verdict == "ok" and not any(
            f.severity == "error" for f in self.findings)

    @property
    def errors(self) -> list:
        return [f for f in self.findings
                if f.severity == "error"]

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ok": self.ok,
                "findings": [f.to_dict() for f in self.findings],
                "rounds_checked": self.rounds_checked,
                "rounds_accepted": self.rounds_accepted,
                "rounds_rejected": self.rounds_rejected,
                "total_proposed": self.total_proposed,
                "total_accepted": self.total_accepted,
                "total_emitted": self.total_emitted,
                "cumulative_acceptance_rate":
                    self.cumulative_acceptance_rate}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "rounds checked: %d, accepted: %d, rejected: %d"
            % (self.rounds_checked, self.rounds_accepted,
               self.rounds_rejected),
            "draft tokens proposed: %d, accepted: %d, "
            "emitted: %d" % (self.total_proposed,
                              self.total_accepted,
                              self.total_emitted),
        ]
        if self.cumulative_acceptance_rate is not None:
            lines.append(
                "cumulative acceptance rate: %.4f"
                % self.cumulative_acceptance_rate)
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


def _token_tuple(value: Any, label: str) -> tuple:
    if isinstance(value, (str, bytes)) or value is None:
        raise ValueError(
            "%s must be a list of token ids" % label)
    try:
        return tuple(value)
    except TypeError:
        raise ValueError(
            "%s must be a list of token ids" % label)


class SpeculativeLedger:
    """The live gate for speculative decoding rounds.

    Every method takes the current step index as ``at``;
    the clock only moves forward. Each sequence carries
    an expected KV length before its next round, set by
    the last accepted round, and a finished sequence
    refuses further rounds. Totals count accepted rounds
    only, so a refused round cannot inflate the reported
    acceptance rate.
    """

    def __init__(self, policy: SpeculativePolicy):
        if not isinstance(policy, SpeculativePolicy):
            raise ValueError(
                "policy must be a SpeculativePolicy")
        self.policy = policy
        self._rounds: set = set()
        self._sequences: dict = {}
        self._last_step: Optional[int] = None
        self.checked = 0
        self.accepted_rounds = 0
        self.rejected_rounds = 0
        self.total_proposed = 0
        self.total_accepted = 0
        self.total_emitted = 0

    @property
    def cumulative_acceptance_rate(self) -> Optional[float]:
        if not self.total_proposed:
            return None
        return self.total_accepted / self.total_proposed

    def _decision(self, allowed, kind, message, **kw):
        return SpeculativeDecision(
            allowed=allowed, kind=kind, message=message,
            rounds_checked=self.checked,
            rounds_accepted=self.accepted_rounds,
            rounds_rejected=self.rejected_rounds,
            total_proposed=self.total_proposed,
            total_accepted=self.total_accepted,
            total_emitted=self.total_emitted,
            cumulative_acceptance_rate=(
                self.cumulative_acceptance_rate), **kw)

    def _evaluate(self, round_id, at, sequence_id,
                  draft_tokens, accepted_count,
                  emitted_tokens, kv_length_before,
                  kv_retained_length, kv_rolled_back,
                  draft_version, target_version,
                  temperature, top_p, target_forwards,
                  finished, claimed_acceptance_rate,
                  claimed_tokens_per_target_forward):
        """Check one round. Returns (findings, stats)."""
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(SpeculativeFinding(
                kind, message, step_index=at,
                round_id=round_id, sequence_id=sequence_id))

        draft = _token_tuple(draft_tokens, "draft_tokens")
        emitted = _token_tuple(emitted_tokens,
                               "emitted_tokens")
        stats = {"proposed": len(draft),
                 "accepted": accepted_count
                 if _is_int(accepted_count) else 0,
                 "emitted": len(emitted),
                 "acceptance_rate": None,
                 "tokens_per_target_forward": None,
                 "kv_retained_length": None}

        sequence = self._sequences.get(sequence_id)
        if sequence is not None and sequence["finished"]:
            add("sequence_finished",
                "round %r runs on sequence %r after it "
                "finished; a finished sequence takes no "
                "further rounds" % (round_id, sequence_id))

        for label, tokens in (("draft", draft),
                              ("emitted", emitted)):
            for token in tokens:
                if not _is_int(token) or token < 0:
                    add("invalid_token",
                        "round %r carries %s token %r; token "
                        "ids must be integers >= 0"
                        % (round_id, label, token))
                elif policy.vocab_size is not None \
                        and token >= policy.vocab_size:
                    add("token_out_of_vocab",
                        "round %r carries %s token %d "
                        "outside the declared vocabulary of "
                        "%d" % (round_id, label, token,
                                policy.vocab_size))
        if len(draft) > policy.max_draft_tokens:
            add("draft_length_exceeded",
                "round %r proposes %d draft tokens against "
                "a declared maximum of %d"
                % (round_id, len(draft),
                   policy.max_draft_tokens))
        if not _is_int(accepted_count) or accepted_count < 0:
            add("invalid_accepted_count",
                "round %r claims accepted count %r; it must "
                "be an integer >= 0"
                % (round_id, accepted_count))
            accepted_count = 0
            stats["accepted"] = 0
        elif accepted_count > len(draft):
            add("accepted_exceeds_draft",
                "round %r claims %d accepted tokens from a "
                "draft of %d; acceptance cannot exceed the "
                "proposal" % (round_id, accepted_count,
                              len(draft)))
        if not isinstance(finished, bool):
            add("invalid_finished_flag",
                "round %r claims finished %r; it must be a "
                "bool" % (round_id, finished))
            finished = False
        if not _is_int(target_forwards) \
                or target_forwards < 1:
            add("invalid_target_forwards",
                "round %r claims %r target forwards; a "
                "verification round runs the target at "
                "least once" % (round_id, target_forwards))
            target_forwards = 1
        if not _is_int(kv_length_before) \
                or kv_length_before < 0:
            add("invalid_kv_length",
                "round %r claims KV length before %r; it "
                "must be an integer >= 0"
                % (round_id, kv_length_before))
            kv_length_before = 0

        accepted = min(accepted_count, len(draft))
        if len(draft):
            stats["acceptance_rate"] = (
                accepted_count / len(draft)
                if accepted_count <= len(draft) else None)
        stats["tokens_per_target_forward"] = (
            len(emitted) / target_forwards)
        stats["kv_retained_length"] = (
            kv_length_before + accepted)

        # Emitted shape: accepted prefix plus one token.
        if tuple(emitted[:accepted]) != tuple(draft[:accepted]):
            add("emitted_prefix_mismatch",
                "round %r emits %r but the accepted draft "
                "prefix is %r; accepted tokens must reach "
                "the output unchanged"
                % (round_id, list(emitted[:accepted]),
                   list(draft[:accepted])))
        finished_on_prefix = (
            finished and len(emitted) == accepted
            and accepted > 0)
        if len(emitted) > accepted + 1:
            add("tokens_after_rejection",
                "round %r emits %d tokens with %d accepted; "
                "only the accepted prefix plus one "
                "correction or bonus token may leave the "
                "round, so the rest leaked past the first "
                "rejection" % (round_id, len(emitted),
                               accepted))
        elif len(emitted) == accepted and not finished_on_prefix:
            add("missing_correction_or_bonus",
                "round %r emits only the %d accepted "
                "tokens; a verification round also emits "
                "the correction after a rejection or the "
                "bonus after a full accept"
                % (round_id, accepted))
        elif len(emitted) < accepted:
            add("emitted_shorter_than_accepted",
                "round %r emits %d tokens but claims %d "
                "accepted; accepted tokens cannot vanish "
                "from the output" % (round_id, len(emitted),
                                     accepted))

        effective_temperature = (
            temperature if temperature is not None
            else policy.temperature)
        if accepted < len(draft) \
                and len(emitted) == accepted + 1 \
                and effective_temperature is not None \
                and _is_number(effective_temperature) \
                and effective_temperature == 0 \
                and emitted[accepted] == draft[accepted]:
            add("greedy_correction_equals_rejected",
                "round %r corrects the rejected token %d "
                "with itself under greedy decoding; a "
                "target whose top choice matched the draft "
                "would have accepted it"
                % (round_id, draft[accepted]))

        if policy.eos_token is not None \
                and policy.eos_token in emitted:
            if emitted[-1] != policy.eos_token:
                add("eos_not_last",
                    "round %r emits tokens after the end of "
                    "sequence token %d"
                    % (round_id, policy.eos_token))
            elif not finished:
                add("eos_without_finish",
                    "round %r emits the end of sequence "
                    "token %d without finishing the "
                    "sequence" % (round_id, policy.eos_token))

        # KV accounting and sequence continuity.
        if kv_retained_length is not None and (
                not _is_int(kv_retained_length)
                or kv_retained_length
                != kv_length_before + accepted):
            add("kv_retained_mismatch",
                "round %r retains KV length %r; after "
                "verification the cache must hold the %d "
                "entries before plus the %d accepted, "
                "with rejected suffix entries rolled back"
                % (round_id, kv_retained_length,
                   kv_length_before, accepted))
        if kv_rolled_back is not None and (
                not _is_int(kv_rolled_back)
                or kv_rolled_back != len(draft) - accepted):
            add("kv_rollback_mismatch",
                "round %r rolls back %r KV entries; the "
                "rejected suffix is %d entries"
                % (round_id, kv_rolled_back,
                   len(draft) - accepted))
        if sequence is not None \
                and not sequence["finished"] \
                and kv_length_before \
                != sequence["expected_kv_before"]:
            add("kv_continuity_mismatch",
                "round %r starts sequence %r at KV length "
                "%d; the previous accepted round left the "
                "sequence at %d once its correction or "
                "bonus token was processed"
                % (round_id, sequence_id, kv_length_before,
                   sequence["expected_kv_before"]))

        # Declared pins.
        if policy.draft_version is not None \
                and draft_version != policy.draft_version:
            add("draft_version_mismatch",
                "round %r names draft version %r against "
                "the declared %r"
                % (round_id, draft_version,
                   policy.draft_version))
        if policy.target_version is not None \
                and target_version != policy.target_version:
            add("target_version_mismatch",
                "round %r names target version %r against "
                "the declared %r"
                % (round_id, target_version,
                   policy.target_version))
        if policy.temperature is not None and (
                not _is_number(temperature)
                or abs(temperature - policy.temperature)
                > policy.claim_tolerance):
            add("temperature_mismatch",
                "round %r claims temperature %r against "
                "the declared %r"
                % (round_id, temperature,
                   policy.temperature))
        if policy.top_p is not None and (
                not _is_number(top_p)
                or abs(top_p - policy.top_p)
                > policy.claim_tolerance):
            add("top_p_mismatch",
                "round %r claims top p %r against the "
                "declared %r" % (round_id, top_p,
                                 policy.top_p))

        # Claimed statistics, recomputed.
        if claimed_acceptance_rate is not None:
            actual = stats["acceptance_rate"]
            if actual is None or not _is_number(
                    claimed_acceptance_rate) or abs(
                    claimed_acceptance_rate - actual) \
                    > policy.claim_tolerance:
                add("claimed_acceptance_rate_mismatch",
                    "round %r claims acceptance rate %r; "
                    "the recorded counts give %r"
                    % (round_id, claimed_acceptance_rate,
                       actual))
        if claimed_tokens_per_target_forward is not None:
            actual = stats["tokens_per_target_forward"]
            if not _is_number(
                    claimed_tokens_per_target_forward) \
                    or abs(
                        claimed_tokens_per_target_forward
                        - actual) > policy.claim_tolerance:
                add("claimed_tokens_per_forward_mismatch",
                    "round %r claims %r tokens per target "
                    "forward; the recorded counts give %r"
                    % (round_id,
                       claimed_tokens_per_target_forward,
                       actual))

        # Cumulative acceptance floor, judged with this
        # round included so the round that crosses the
        # evidence threshold is the round refused.
        if policy.min_acceptance_rate is not None:
            proposed = self.total_proposed + len(draft)
            accepted_total = (
                self.total_accepted + accepted_count)
            if proposed >= policy.min_draft_tokens_for_rate \
                    and proposed > 0 \
                    and accepted_total / proposed \
                    < policy.min_acceptance_rate:
                add("acceptance_rate_below_floor",
                    "round %r brings the cumulative "
                    "acceptance rate to %.4f over %d draft "
                    "tokens, below the declared floor %.4f; "
                    "the draft is not earning its forwards"
                    % (round_id, accepted_total / proposed,
                       proposed, policy.min_acceptance_rate))
        stats["draft"] = draft
        stats["emitted_tokens"] = emitted
        stats["finished"] = finished
        stats["kv_length_before"] = kv_length_before
        return findings, stats

    def audit_round(self, round_id: str, at: int,
                    sequence_id: str, draft_tokens: Iterable,
                    accepted_count: int,
                    emitted_tokens: Iterable,
                    kv_length_before: int, **kwargs
                    ) -> SpeculativeDecision:
        """Grade a round without mutating anything."""
        findings, stats = self._evaluate(
            round_id, at, sequence_id, draft_tokens,
            accepted_count, emitted_tokens, kv_length_before,
            kwargs.get("kv_retained_length"),
            kwargs.get("kv_rolled_back"),
            kwargs.get("draft_version"),
            kwargs.get("target_version"),
            kwargs.get("temperature"), kwargs.get("top_p"),
            kwargs.get("target_forwards", 1),
            kwargs.get("finished", False),
            kwargs.get("claimed_acceptance_rate"),
            kwargs.get("claimed_tokens_per_target_forward"))
        allowed = not findings
        return self._decision(
            allowed,
            "accepted" if allowed else findings[0].kind,
            "round %r accepts %d of %d draft tokens and "
            "emits %d" % (round_id, stats["accepted"],
                          stats["proposed"], stats["emitted"])
            if allowed else findings[0].message,
            findings=tuple(findings), round_id=round_id,
            sequence_id=sequence_id,
            proposed=stats["proposed"],
            accepted=stats["accepted"],
            emitted=stats["emitted"],
            acceptance_rate=stats["acceptance_rate"],
            tokens_per_target_forward=(
                stats["tokens_per_target_forward"]),
            kv_retained_length=stats["kv_retained_length"])

    def verify_round(self, round_id: str, at: int,
                     sequence_id: str,
                     draft_tokens: Iterable,
                     accepted_count: int,
                     emitted_tokens: Iterable,
                     kv_length_before: int,
                     kv_retained_length: Optional[int] = None,
                     kv_rolled_back: Optional[int] = None,
                     draft_version: Optional[str] = None,
                     target_version: Optional[str] = None,
                     temperature: Optional[float] = None,
                     top_p: Optional[float] = None,
                     target_forwards: int = 1,
                     finished: bool = False,
                     claimed_acceptance_rate: Optional[float]
                     = None,
                     claimed_tokens_per_target_forward:
                     Optional[float] = None
                     ) -> SpeculativeDecision:
        if not isinstance(round_id, str) or not round_id:
            raise ValueError(
                "round_id must be a non-empty string")
        if not isinstance(sequence_id, str) \
                or not sequence_id:
            raise ValueError(
                "sequence_id must be a non-empty string")
        if not _is_int(at) or at < 0:
            raise ValueError(
                "at must be an integer step >= 0")
        self.checked += 1
        if self._last_step is not None and at < self._last_step:
            self.rejected_rounds += 1
            finding = SpeculativeFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at, round_id=round_id,
                sequence_id=sequence_id)
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), round_id=round_id,
                sequence_id=sequence_id)
        self._last_step = at
        if round_id in self._rounds:
            self.rejected_rounds += 1
            finding = SpeculativeFinding(
                "duplicate_round_id",
                "round %r was already verified; each round "
                "needs its own id" % round_id,
                step_index=at, round_id=round_id,
                sequence_id=sequence_id)
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), round_id=round_id,
                sequence_id=sequence_id)
        findings, stats = self._evaluate(
            round_id, at, sequence_id, draft_tokens,
            accepted_count, emitted_tokens, kv_length_before,
            kv_retained_length, kv_rolled_back,
            draft_version, target_version, temperature,
            top_p, target_forwards, finished,
            claimed_acceptance_rate,
            claimed_tokens_per_target_forward)
        if findings:
            self.rejected_rounds += 1
            return self._decision(
                False, findings[0].kind, findings[0].message,
                findings=tuple(findings), round_id=round_id,
                sequence_id=sequence_id,
                proposed=stats["proposed"],
                accepted=stats["accepted"],
                emitted=stats["emitted"],
                acceptance_rate=stats["acceptance_rate"],
                tokens_per_target_forward=(
                    stats["tokens_per_target_forward"]),
                kv_retained_length=stats["kv_retained_length"])
        self._rounds.add(round_id)
        self.accepted_rounds += 1
        self.total_proposed += stats["proposed"]
        self.total_accepted += stats["accepted"]
        self.total_emitted += stats["emitted"]
        self._sequences[sequence_id] = {
            "expected_kv_before": (
                stats["kv_length_before"]
                + stats["emitted"]),
            "finished": stats["finished"],
        }
        return self._decision(
            True, "accepted",
            "round %r accepted: %d of %d draft tokens "
            "accepted, %d emitted, KV retained at %d"
            % (round_id, stats["accepted"],
               stats["proposed"], stats["emitted"],
               stats["kv_retained_length"]),
            round_id=round_id, sequence_id=sequence_id,
            proposed=stats["proposed"],
            accepted=stats["accepted"],
            emitted=stats["emitted"],
            acceptance_rate=stats["acceptance_rate"],
            tokens_per_target_forward=(
                stats["tokens_per_target_forward"]),
            kv_retained_length=stats["kv_retained_length"])


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    nested = args.get("speculative")
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


def check_speculative(source: Any,
                      policy: SpeculativePolicy
                      ) -> SpeculativeReport:
    """Grade a recorded run against speculative rules."""
    ledger = SpeculativeLedger(policy)
    findings: list = []
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        if tool != "speculative_round" \
                and args.get("action") != "round":
            continue
        at = args.get("at", args.get("step_index", index))
        try:
            decision = ledger.verify_round(
                args.get("round_id"), at,
                args.get("sequence_id"),
                args.get("draft_tokens") or [],
                args.get("accepted_count"),
                args.get("emitted_tokens") or [],
                args.get("kv_length_before"),
                kv_retained_length=args.get(
                    "kv_retained_length"),
                kv_rolled_back=args.get("kv_rolled_back"),
                draft_version=args.get("draft_version"),
                target_version=args.get("target_version"),
                temperature=args.get("temperature"),
                top_p=args.get("top_p"),
                target_forwards=args.get(
                    "target_forwards", 1),
                finished=args.get("finished", False),
                claimed_acceptance_rate=args.get(
                    "claimed_acceptance_rate"),
                claimed_tokens_per_target_forward=args.get(
                    "claimed_tokens_per_target_forward"))
        except (ValueError, TypeError) as exc:
            findings.append(SpeculativeFinding(
                "invalid_speculative_record",
                "record %d is not a valid speculative "
                "round: %s" % (index, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(SpeculativeFinding(
                finding.kind, finding.message,
                step_index=index, round_id=finding.round_id,
                sequence_id=finding.sequence_id, tool=tool,
                severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) \
        else "violation"
    return SpeculativeReport(
        verdict=verdict, findings=tuple(findings),
        rounds_checked=ledger.checked,
        rounds_accepted=ledger.accepted_rounds,
        rounds_rejected=ledger.rejected_rounds,
        total_proposed=ledger.total_proposed,
        total_accepted=ledger.total_accepted,
        total_emitted=ledger.total_emitted,
        cumulative_acceptance_rate=(
            ledger.cumulative_acceptance_rate))


def speculative_contract(
        policy: SpeculativePolicy,
        name: str = "speculative-decoding",
        severity: str = "error") -> TrajectoryContract:
    """Package speculative grading as a trajectory contract."""
    def predicate(records):
        report = check_speculative(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("speculative decoding broken at step %s "
                "[%s]: %s" % (first.step_index, first.kind,
                              first.message))
    return TrajectoryContract(name, predicate,
                              severity=severity)


def _seed_policy(**overrides):
    kwargs = {
        "max_draft_tokens": 5,
        "draft_version": "draft-v2",
        "target_version": "target-v7",
        "temperature": 0.0,
        "top_p": 1.0,
        "vocab_size": 1000,
        "eos_token": 2,
    }
    kwargs.update(overrides)
    return SpeculativePolicy(**kwargs)


def _seed_round(**overrides):
    args = {
        "round_id": "round-1", "at": 0,
        "sequence_id": "seq-1",
        "draft_tokens": [11, 12, 13, 14],
        "accepted_count": 2,
        "emitted_tokens": [11, 12, 99],
        "kv_length_before": 40,
        "kv_retained_length": 42,
        "kv_rolled_back": 2,
        "draft_version": "draft-v2",
        "target_version": "target-v7",
        "temperature": 0.0, "top_p": 1.0,
    }
    args.update(overrides)
    return {"tool": "speculative_round", "args": args}


def seeded_speculative_cases() -> list:
    """Planted speculative breaks and clean near misses.

    Each entry carries records, the policy to grade them
    under, whether a break was planted, and the finding
    kind expected for planted breaks.
    """
    policy = _seed_policy()
    cases = []

    def planted(name, kind, records, pol=policy):
        cases.append({"name": name, "planted": True,
                      "kind": kind, "records": records,
                      "policy": pol})

    def clean(name, records, pol=policy):
        cases.append({"name": name, "planted": False,
                      "kind": None, "records": records,
                      "policy": pol})

    planted("draft-too-long", "draft_length_exceeded",
            [_seed_round(
                draft_tokens=[11, 12, 13, 14, 15, 16],
                accepted_count=6,
                emitted_tokens=[11, 12, 13, 14, 15, 16, 99],
                kv_retained_length=46, kv_rolled_back=0)])
    planted("accepted-exceeds-draft",
            "accepted_exceeds_draft",
            [_seed_round(accepted_count=5)])
    planted("accepted-prefix-altered",
            "emitted_prefix_mismatch",
            [_seed_round(emitted_tokens=[11, 77, 99])])
    planted("tokens-after-rejection",
            "tokens_after_rejection",
            [_seed_round(emitted_tokens=[11, 12, 99, 14])])
    planted("missing-correction",
            "missing_correction_or_bonus",
            [_seed_round(emitted_tokens=[11, 12])])
    planted("greedy-correction-repeats-rejected",
            "greedy_correction_equals_rejected",
            [_seed_round(emitted_tokens=[11, 12, 13])])
    planted("kv-keeps-rejected-suffix",
            "kv_retained_mismatch",
            [_seed_round(kv_retained_length=44)])
    planted("kv-rollback-undercounted",
            "kv_rollback_mismatch",
            [_seed_round(kv_rolled_back=1)])
    planted("kv-continuity-broken",
            "kv_continuity_mismatch",
            [_seed_round(),
             _seed_round(round_id="round-2", at=1,
                         kv_length_before=45,
                         kv_retained_length=47)])
    planted("draft-version-swapped",
            "draft_version_mismatch",
            [_seed_round(draft_version="draft-v3")])
    planted("target-version-swapped",
            "target_version_mismatch",
            [_seed_round(target_version="target-v8")])
    planted("temperature-drifted", "temperature_mismatch",
            [_seed_round(temperature=0.7)])
    planted("top-p-drifted", "top_p_mismatch",
            [_seed_round(top_p=0.9)])
    planted("acceptance-rate-inflated",
            "claimed_acceptance_rate_mismatch",
            [_seed_round(claimed_acceptance_rate=0.9)])
    planted("tokens-per-forward-inflated",
            "claimed_tokens_per_forward_mismatch",
            [_seed_round(
                claimed_tokens_per_target_forward=5.0)])
    planted("token-out-of-vocab", "token_out_of_vocab",
            [_seed_round(emitted_tokens=[11, 12, 1000])])
    planted("eos-not-last", "eos_not_last",
            [_seed_round(emitted_tokens=[11, 12, 2, 99],
                         finished=True)])
    planted("duplicate-round", "duplicate_round_id",
            [_seed_round(),
             _seed_round(at=1, kv_length_before=43,
                         kv_retained_length=45)])
    planted("round-after-finish", "sequence_finished",
            [_seed_round(
                draft_tokens=[11, 2], accepted_count=2,
                emitted_tokens=[11, 2], finished=True,
                kv_retained_length=42, kv_rolled_back=0),
             _seed_round(round_id="round-2", at=1,
                         kv_length_before=42,
                         kv_retained_length=44)])
    planted("acceptance-below-floor",
            "acceptance_rate_below_floor",
            [_seed_round(
                draft_tokens=[11, 12, 13, 14, 15],
                accepted_count=1,
                emitted_tokens=[11, 99],
                kv_retained_length=41, kv_rolled_back=4)],
            _seed_policy(min_acceptance_rate=0.5,
                         min_draft_tokens_for_rate=5))

    clean("partial-accept-with-correction", [_seed_round()])
    clean("full-accept-with-bonus",
          [_seed_round(accepted_count=4,
                       emitted_tokens=[11, 12, 13, 14, 99],
                       kv_retained_length=44,
                       kv_rolled_back=0)])
    clean("empty-draft-plain-token",
          [_seed_round(draft_tokens=[], accepted_count=0,
                       emitted_tokens=[99],
                       kv_retained_length=40,
                       kv_rolled_back=0)])
    clean("sampling-correction-may-repeat",
          [_seed_round(emitted_tokens=[11, 12, 13],
                       temperature=0.7)],
          _seed_policy(temperature=0.7))
    clean("finished-on-accepted-eos",
          [_seed_round(draft_tokens=[11, 2],
                       accepted_count=2,
                       emitted_tokens=[11, 2],
                       finished=True,
                       kv_retained_length=42,
                       kv_rolled_back=0)])
    clean("exact-claims",
          [_seed_round(claimed_acceptance_rate=0.5,
                       claimed_tokens_per_target_forward=3.0)])
    clean("second-round-continuity",
          [_seed_round(),
           _seed_round(round_id="round-2", at=1,
                       kv_length_before=43,
                       kv_retained_length=45)])
    clean("undeclared-pins-pass",
          [_seed_round(draft_version="anything",
                       target_version="else",
                       temperature=0.7, top_p=0.9)],
          SpeculativePolicy(max_draft_tokens=5))
    return cases


def evaluate_speculative(
        cases: Optional[list] = None) -> dict:
    cases = (seeded_speculative_cases()
             if cases is None else cases)
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_speculative(
            entry["records"], entry["policy"])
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
            "false_positives": false_positives,
            "clean": clean}
