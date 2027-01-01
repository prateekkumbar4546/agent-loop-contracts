"""Sampling contracts.

A sampler turns one row of logits into one chosen token,
and almost every interesting failure is silent. A top-p
filter applied before temperature instead of after keeps
a different nucleus than the settings name. A nucleus
that keeps one token past the cumulative mass bound
admits a tail token the caller believed was excluded,
and a nucleus that stops one token early truncates the
distribution the caller asked for. A min-p threshold
taken against the renormalised top probability instead
of the original one keeps tokens that should have been
cut. Penalties applied with the wrong sign, or a logit
bias dropped on the floor, shift the distribution while
the recorded settings still claim the old one. A greedy
run that picks the second token, a temperature changed
mid sequence, a banned token that survives the filter,
or a chosen token outside the kept set all produce
output that looks sampled and is not what was declared.
And when a uniform variate is recorded for replay, a
chosen token whose cumulative interval does not contain
that variate means the replay and the run have already
diverged.

The mechanism here is a draw and finish record stream
checked against a declared policy. Each draw records
the candidate logits, the sampling settings, and the
chosen token. The gate recomputes the distribution in
one declared order: repetition penalty first (a
positive logit divided by the penalty, a negative one
multiplied, matching the usual sign convention), then
presence and frequency penalties subtracted by count,
then logit bias added, then banned tokens removed,
then temperature scaling and softmax, then top-k, then
the top-p nucleus as the smallest prefix whose
cumulative mass reaches the bound, then min-p against
the original top probability, then renormalisation
over the kept set. Temperature zero is greedy: the
kept set is the single highest adjusted logit, ties to
the lowest token id, and the chosen token must be it.
Claimed kept tokens, claimed renormalised
probabilities, claimed adjusted logits, claimed kept
mass before renormalisation, and claimed entropy all
recompute. A recorded uniform variate in [0, 1) must
fall in the chosen token's cumulative interval over
the kept set in descending probability order, ties to
the lowest token id, so a replay either reproduces the
draw or is named. Draws for one sequence carry
consecutive positions from zero, the settings and
model id pinned by the first draw hold for the whole
sequence unless the policy allows a change, an end of
sequence token closes the sequence to further draws,
and finishing records the draw count.

``SamplingPolicy`` declares the gate. Policies
serialise with ``to_dict`` and ``from_dict``, unknown
fields rejected, fingerprint verified against
contents.

``SamplingLedger`` is the live gate. ``verify_draw``
and ``verify_finish`` check one record and either
accept it, advancing the sequence, or refuse it naming
every break found. The ``audit_`` variants run the
same checks without mutating anything.

``check_sampling`` grades a recorded run, trace, or
record list after the fact. Records name
``sample_draw`` or ``sample_finish``, or carry an
``action`` of draw or finish in ``args``, nested under
``args["sampling"]`` or flat. Findings name the
failure, and ``sampling_contract`` packages the grading
as a trajectory contract.

Honest limits. These contracts grade recorded logits,
settings, and chosen tokens, not the model that
produced the logits. A consistent draw can still come
from the wrong prompt, the wrong checkpoint, or a
truncated candidate list: unless the policy requires
the full vocabulary, tokens missing from the record
are invisible, and the recomputed probabilities are
probabilities over the recorded candidates, not over
the vocabulary. The filter order is the declared one
above; a stack that filters in a different order will
be refused even when its own order is internally
consistent, so the order has to match the serving
stack being graded. A uniform variate proves the
chosen token matches that variate under the declared
order, not that the variate came from the recorded
seed, and nothing here sees the random number
generator, the tokenizer, or whether the chosen token
was the one actually emitted downstream.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional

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


def _token_key(key: Any) -> Optional[int]:
    """Normalise a token id from a record mapping key."""
    if _is_int(key):
        return key
    if isinstance(key, str):
        try:
            value = int(key, 10)
        except ValueError:
            return None
        if str(value) == key.strip() or key.strip() in (
                "+%d" % value,):
            return value
    return None


def adjusted_logits(logits: dict, counts: Optional[dict] = None,
                    presence_penalty: float = 0.0,
                    frequency_penalty: float = 0.0,
                    repetition_penalty: float = 1.0,
                    logit_bias: Optional[dict] = None) -> dict:
    """Logits after penalties and bias, in declared order.

    Repetition penalty applies first and only to tokens
    already seen: a positive logit is divided by the
    penalty and a negative one multiplied, so a penalty
    above one always pushes a seen token down. Presence
    and frequency penalties are then subtracted, and
    logit bias added last.
    """
    counts = counts or {}
    bias = logit_bias or {}
    out = {}
    for token, value in logits.items():
        seen = counts.get(token, 0)
        adjusted = float(value)
        if seen > 0 and repetition_penalty != 1.0:
            if adjusted > 0:
                adjusted = adjusted / repetition_penalty
            elif adjusted < 0:
                adjusted = adjusted * repetition_penalty
        if seen > 0:
            adjusted -= presence_penalty
            adjusted -= frequency_penalty * seen
        adjusted += float(bias.get(token, 0.0))
        out[token] = adjusted
    return out


def softmax_probabilities(logits: dict,
                          temperature: float = 1.0) -> dict:
    """Temperature scaled softmax over the given logits."""
    if not logits:
        return {}
    if temperature == 0:
        best = min(logits, key=lambda t: (-logits[t], t))
        return {token: 1.0 if token == best else 0.0
                for token in logits}
    scaled = {token: value / temperature
              for token, value in logits.items()}
    peak = max(scaled.values())
    weights = {token: math.exp(value - peak)
               for token, value in scaled.items()}
    total = sum(weights.values())
    return {token: weight / total
            for token, weight in weights.items()}


def _sorted_tokens(probabilities: dict) -> list:
    return sorted(probabilities,
                  key=lambda t: (-probabilities[t], t))


def kept_tokens(probabilities: dict, top_k: Optional[int] = None,
                top_p: float = 1.0, min_p: float = 0.0) -> list:
    """Kept set after top-k, top-p, then min-p, in order.

    The nucleus is the smallest prefix of the remaining
    tokens, in descending probability order, whose
    cumulative mass over the full distribution reaches
    ``top_p``. Min-p keeps tokens whose original
    probability is at least ``min_p`` times the original
    top probability. The top token always survives.
    """
    order = _sorted_tokens(probabilities)
    if not order:
        return []
    if top_k is not None:
        order = order[:top_k]
    if top_p < 1.0:
        kept = []
        cumulative = 0.0
        for token in order:
            kept.append(token)
            cumulative += probabilities[token]
            if cumulative >= top_p:
                break
        order = kept
    if min_p > 0.0:
        top = max(probabilities.values())
        threshold = min_p * top
        order = [token for token in order
                 if probabilities[token] >= threshold]
        if not order:
            order = [_sorted_tokens(probabilities)[0]]
    return order


def renormalised(probabilities: dict, kept: list) -> dict:
    """Probabilities over the kept set, summing to one."""
    mass = sum(probabilities[token] for token in kept)
    if mass <= 0:
        return {}
    return {token: probabilities[token] / mass
            for token in kept}


def entropy(probabilities: dict) -> float:
    """Shannon entropy in nats of a probability mapping."""
    return -sum(p * math.log(p) for p in probabilities.values()
                if p > 0)


def inverse_cdf_choice(kept: list, probabilities: dict,
                       uniform: float) -> Optional[int]:
    """Token whose cumulative interval contains ``uniform``.

    Intervals follow the kept order. A variate exactly
    on a boundary belongs to the next token, matching
    the half open [0, 1) range of the variate.
    """
    cumulative = 0.0
    for token in kept:
        cumulative += probabilities.get(token, 0.0)
        if uniform < cumulative:
            return token
    return kept[-1] if kept else None


@dataclass(frozen=True)
class SamplingPolicy:
    """The declared sampling gate.

    ``vocab_size`` bounds token ids, and
    ``require_full_vocabulary`` requires every draw to
    record logits for the whole vocabulary, which is
    the only way missing candidates become visible.
    ``banned_token_ids`` are removed before the softmax.
    ``allow_greedy`` permits temperature zero.
    ``min_temperature`` and ``max_temperature`` bound
    positive temperatures. ``max_candidates`` caps the
    recorded candidate list, ``max_draws_per_sequence``
    caps one sequence, and ``max_entropy`` caps the
    renormalised entropy of one draw in nats.
    ``eos_token_id`` closes a sequence when chosen.
    ``require_uniform`` requires a recorded uniform
    variate on every non greedy draw, and
    ``require_claimed_kept`` and
    ``require_claimed_probabilities`` require those
    claims on every draw. ``pin_settings`` holds the
    first draw's settings and model id for the whole
    sequence, and ``pinned_model_id`` pins the model
    across sequences. ``claim_tolerance`` is the
    absolute tolerance for recomputed claims.
    """

    vocab_size: Optional[int] = None
    require_full_vocabulary: bool = False
    banned_token_ids: tuple = ()
    allow_greedy: bool = True
    min_temperature: float = 0.0
    max_temperature: float = 2.0
    max_candidates: Optional[int] = None
    max_draws_per_sequence: Optional[int] = None
    max_entropy: Optional[float] = None
    eos_token_id: Optional[int] = None
    require_uniform: bool = False
    require_claimed_kept: bool = False
    require_claimed_probabilities: bool = False
    pin_settings: bool = True
    pinned_model_id: Optional[str] = None
    claim_tolerance: float = 1e-6

    def __post_init__(self):
        if self.vocab_size is not None and (
                not _is_int(self.vocab_size)
                or self.vocab_size < 1):
            raise ValueError(
                "vocab_size must be an integer >= 1 or None")
        if self.require_full_vocabulary and \
                self.vocab_size is None:
            raise ValueError(
                "require_full_vocabulary needs vocab_size")
        banned = tuple(self.banned_token_ids)
        for token in banned:
            if not _is_int(token) or token < 0:
                raise ValueError(
                    "banned_token_ids must be integers >= 0")
            if self.vocab_size is not None and \
                    token >= self.vocab_size:
                raise ValueError(
                    "banned token %d is outside the "
                    "vocabulary" % token)
        if len(set(banned)) != len(banned):
            raise ValueError(
                "banned_token_ids must not repeat")
        object.__setattr__(self, "banned_token_ids",
                           tuple(sorted(banned)))
        for name in ("require_full_vocabulary",
                     "allow_greedy", "require_uniform",
                     "require_claimed_kept",
                     "require_claimed_probabilities",
                     "pin_settings"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError("%s must be a bool" % name)
        if not _is_number(self.min_temperature) or \
                self.min_temperature < 0:
            raise ValueError(
                "min_temperature must be a number >= 0")
        if not _is_number(self.max_temperature) or \
                self.max_temperature <= 0:
            raise ValueError(
                "max_temperature must be a number > 0")
        if self.min_temperature > self.max_temperature:
            raise ValueError(
                "min_temperature must not exceed "
                "max_temperature")
        for name in ("max_candidates",
                     "max_draws_per_sequence"):
            value = getattr(self, name)
            if value is not None and (
                    not _is_int(value) or value < 1):
                raise ValueError(
                    "%s must be an integer >= 1 or None" % name)
        if self.max_entropy is not None and (
                not _is_number(self.max_entropy)
                or self.max_entropy < 0):
            raise ValueError(
                "max_entropy must be a number >= 0 or None")
        if self.eos_token_id is not None:
            if not _is_int(self.eos_token_id) or \
                    self.eos_token_id < 0:
                raise ValueError(
                    "eos_token_id must be an integer >= 0 "
                    "or None")
            if self.vocab_size is not None and \
                    self.eos_token_id >= self.vocab_size:
                raise ValueError(
                    "eos_token_id is outside the vocabulary")
            if self.eos_token_id in banned:
                raise ValueError(
                    "eos_token_id must not be banned")
        if self.pinned_model_id is not None and (
                not isinstance(self.pinned_model_id, str)
                or not self.pinned_model_id):
            raise ValueError(
                "pinned_model_id must be a non empty "
                "string or None")
        if not _is_number(self.claim_tolerance) or \
                self.claim_tolerance < 0:
            raise ValueError(
                "claim_tolerance must be a number >= 0")

    def _contents(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "require_full_vocabulary":
                self.require_full_vocabulary,
            "banned_token_ids": list(self.banned_token_ids),
            "allow_greedy": self.allow_greedy,
            "min_temperature": self.min_temperature,
            "max_temperature": self.max_temperature,
            "max_candidates": self.max_candidates,
            "max_draws_per_sequence":
                self.max_draws_per_sequence,
            "max_entropy": self.max_entropy,
            "eos_token_id": self.eos_token_id,
            "require_uniform": self.require_uniform,
            "require_claimed_kept":
                self.require_claimed_kept,
            "require_claimed_probabilities":
                self.require_claimed_probabilities,
            "pin_settings": self.pin_settings,
            "pinned_model_id": self.pinned_model_id,
            "claim_tolerance": self.claim_tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "SamplingPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls()._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        contents["banned_token_ids"] = tuple(
            contents["banned_token_ids"])
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != \
                _fingerprint({**contents,
                              "banned_token_ids":
                              list(contents[
                                  "banned_token_ids"])}):
            raise ValueError(
                "policy fingerprint does not match its "
                "contents")
        return cls(**contents)


@dataclass(frozen=True)
class SamplingFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    sequence_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind,
                "message": self.message,
                "step_index": self.step_index,
                "sequence_id": self.sequence_id,
                "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class SamplingDecision:
    """The verdict for one sampling record."""

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    at: Optional[int] = None
    sequence_id: Optional[str] = None
    position: Optional[int] = None
    chosen_token: Optional[int] = None
    kept: tuple = ()
    probabilities: tuple = ()
    kept_mass: float = 0.0
    entropy: float = 0.0
    top_probability: float = 0.0
    chosen_probability: float = 0.0
    draws: int = 0
    finished: bool = False
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0

    def to_dict(self) -> dict:
        return {"allowed": self.allowed,
                "kind": self.kind,
                "message": self.message,
                "findings": [f.to_dict()
                             for f in self.findings],
                "at": self.at,
                "sequence_id": self.sequence_id,
                "position": self.position,
                "chosen_token": self.chosen_token,
                "kept": list(self.kept),
                "probabilities": {
                    str(token): prob
                    for token, prob in self.probabilities},
                "kept_mass": self.kept_mass,
                "entropy": self.entropy,
                "top_probability": self.top_probability,
                "chosen_probability":
                    self.chosen_probability,
                "draws": self.draws,
                "finished": self.finished,
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected}


@dataclass
class SamplingReport:
    verdict: str
    findings: tuple = ()
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    draws: int = 0
    finishes: int = 0
    sequences: int = 0
    live_sequences: int = 0
    finished_sequences: int = 0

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
                "findings": [f.to_dict()
                             for f in self.findings],
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected,
                "draws": self.draws,
                "finishes": self.finishes,
                "sequences": self.sequences,
                "live_sequences": self.live_sequences,
                "finished_sequences":
                    self.finished_sequences}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "records checked: %d, accepted: %d, "
            "rejected: %d" % (self.records_checked,
                               self.records_accepted,
                               self.records_rejected),
            "draws: %d, finishes: %d, sequences: %d, "
            "live sequences: %d, finished sequences: %d"
            % (self.draws, self.finishes, self.sequences,
               self.live_sequences,
               self.finished_sequences),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


def _empty_state() -> dict:
    return {"sequences": {}}


class SamplingLedger:
    """The live gate for sampling records.

    Every method takes the current step index as ``at``;
    the clock only moves forward. The ledger holds each
    sequence's next position, pinned settings and model
    id, draw count, and whether it finished or ended on
    the end of sequence token.
    """

    def __init__(self, policy: SamplingPolicy):
        if not isinstance(policy, SamplingPolicy):
            raise ValueError(
                "policy must be a SamplingPolicy")
        self.policy = policy
        self._state = _empty_state()
        self._last_step: Optional[int] = None
        self.checked = 0
        self.accepted = 0
        self.rejected = 0
        self.draws = 0
        self.finishes = 0

    def _decision(self, allowed, kind, message, state,
                  sequence_id=None, **kw):
        seq = state["sequences"].get(sequence_id) \
            if sequence_id else None
        defaults = {
            "sequence_id": sequence_id,
            "draws": seq["draws"] if seq else 0,
            "finished": bool(seq and seq["finished"]),
            "records_checked": self.checked,
            "records_accepted": self.accepted,
            "records_rejected": self.rejected,
        }
        defaults.update(kw)
        return SamplingDecision(
            allowed=allowed, kind=kind, message=message,
            **defaults)

    def _close(self, claimed, actual) -> bool:
        return _is_number(claimed) and abs(
            claimed - actual) <= max(
                self.policy.claim_tolerance,
                self.policy.claim_tolerance * abs(actual))

    def _run(self, at, evaluate, counter, sequence_id=None,
             audit=False):
        if not _is_int(at) or at < 0:
            raise ValueError(
                "at must be an integer step >= 0")
        if audit:
            state = copy.deepcopy(self._state)
            findings, info = evaluate(state)
            info.pop("message", None)
            allowed = not findings
            return self._decision(
                allowed,
                "ok" if allowed else findings[0].kind,
                "audit: record would be %s"
                % ("accepted" if allowed else "refused"),
                state, sequence_id=sequence_id, at=at,
                findings=tuple(findings), **info)
        self.checked += 1
        if self._last_step is not None \
                and at < self._last_step:
            self.rejected += 1
            finding = SamplingFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at, sequence_id=sequence_id)
            return self._decision(
                False, finding.kind, finding.message,
                self._state, sequence_id=sequence_id, at=at,
                findings=(finding,))
        self._last_step = at
        state = copy.deepcopy(self._state)
        findings, info = evaluate(state)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind,
                findings[0].message, self._state,
                sequence_id=sequence_id, at=at,
                findings=tuple(findings), **info)
        self._state = state
        self.accepted += 1
        setattr(self, counter, getattr(self, counter) + 1)
        return self._decision(
            True, "ok", info.pop("message", "accepted"),
            self._state, sequence_id=sequence_id, at=at,
            **info)

    # Record normalisation.

    def _normalise_map(self, value, name, add, integer=False):
        """Token id mapping with int keys, or None."""
        if value is None:
            return {}
        if not isinstance(value, dict):
            add("invalid_sampling_record",
                "%s must be a mapping from token id to "
                "value" % name)
            return None
        out = {}
        for key, item in value.items():
            token = _token_key(key)
            if token is None or token < 0:
                add("invalid_token_id",
                    "%s names token %r, which is not a "
                    "token id >= 0" % (name, key))
                continue
            if token in out:
                add("duplicate_token",
                    "%s names token %d twice" % (name, token))
                continue
            if integer:
                if not _is_int(item) or item < 0:
                    add("invalid_sampling_record",
                        "%s for token %d must be an "
                        "integer >= 0" % (name, token))
                    continue
            elif not _is_number(item):
                add("invalid_sampling_record",
                    "%s for token %d must be a finite "
                    "number" % (name, token))
                continue
            out[token] = item
        return out

    def _evaluate_draw(self, state, at, sequence_id, position,
                       logits, chosen_token, settings, extra):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(SamplingFinding(
                kind, message, step_index=at,
                sequence_id=sequence_id
                if isinstance(sequence_id, str) else None))

        info = {"position": position
                if _is_int(position) else None,
                "chosen_token": chosen_token
                if _is_int(chosen_token) else None}
        if not isinstance(sequence_id, str) \
                or not sequence_id:
            add("invalid_sampling_record",
                "sequence_id must be a non empty string")
            return findings, info
        seq = state["sequences"].get(sequence_id)
        if seq is not None and seq["finished"]:
            add("sequence_finished",
                "draw for sequence %s after it finished; "
                "a finished sequence does not draw again"
                % sequence_id)
        elif seq is not None and seq["ended"]:
            add("draw_after_eos",
                "draw for sequence %s after the end of "
                "sequence token; the sequence already "
                "ended" % sequence_id)
        expected_position = seq["draws"] if seq else 0
        if not _is_int(position) or position < 0:
            add("invalid_position",
                "position must be an integer >= 0")
        elif position != expected_position:
            add("position_gap",
                "draw position %d for sequence %s, "
                "expected %d; positions run consecutively "
                "from zero" % (position, sequence_id,
                               expected_position))
        if policy.max_draws_per_sequence is not None and \
                expected_position >= \
                policy.max_draws_per_sequence:
            add("draw_capacity_exceeded",
                "sequence %s already drew %d tokens, the "
                "declared cap" % (sequence_id,
                                  expected_position))

        temperature = settings["temperature"]
        top_p = settings["top_p"]
        top_k = settings["top_k"]
        min_p = settings["min_p"]
        if not _is_number(temperature) or temperature < 0:
            add("invalid_temperature",
                "temperature must be a number >= 0")
            temperature = 1.0
        elif temperature == 0:
            if not policy.allow_greedy:
                add("greedy_not_allowed",
                    "temperature zero is greedy decoding, "
                    "which this policy does not allow")
        elif temperature < policy.min_temperature or \
                temperature > policy.max_temperature:
            add("temperature_out_of_bounds",
                "temperature %s is outside the declared "
                "[%s, %s] range"
                % (temperature, policy.min_temperature,
                   policy.max_temperature))
        if not _is_number(top_p) or not 0 < top_p <= 1:
            add("invalid_top_p",
                "top_p must be in (0, 1]")
            top_p = 1.0
        if top_k is not None and (
                not _is_int(top_k) or top_k < 1):
            add("invalid_top_k",
                "top_k must be an integer >= 1 or None")
            top_k = None
        if not _is_number(min_p) or not 0 <= min_p <= 1:
            add("invalid_min_p",
                "min_p must be in [0, 1]")
            min_p = 0.0
        for name in ("presence_penalty",
                     "frequency_penalty"):
            if not _is_number(settings[name]):
                add("invalid_sampling_record",
                    "%s must be a finite number" % name)
                settings[name] = 0.0
        if not _is_number(settings["repetition_penalty"]) \
                or settings["repetition_penalty"] <= 0:
            add("invalid_repetition_penalty",
                "repetition_penalty must be a number > 0")
            settings["repetition_penalty"] = 1.0

        model_id = extra.get("model_id")
        if model_id is not None and (
                not isinstance(model_id, str)
                or not model_id):
            add("invalid_sampling_record",
                "model_id must be a non empty string")
            model_id = None
        if policy.pinned_model_id is not None and \
                model_id != policy.pinned_model_id:
            add("model_mismatch",
                "draw names model %r, the policy pins %r"
                % (model_id, policy.pinned_model_id))
        pinned = (temperature, top_p, top_k, min_p,
                  settings["presence_penalty"],
                  settings["frequency_penalty"],
                  settings["repetition_penalty"], model_id)
        if seq is not None and policy.pin_settings and \
                seq["settings"] is not None and \
                pinned != seq["settings"]:
            add("settings_changed",
                "sampling settings changed mid sequence "
                "for %s; the first draw pinned them, so "
                "the sequence is not one distribution "
                "family" % sequence_id)

        raw = self._normalise_map(logits, "logits", add)
        counts = self._normalise_map(
            extra.get("counts"), "counts", add, integer=True)
        bias = self._normalise_map(
            extra.get("logit_bias"), "logit_bias", add)
        if raw is None or counts is None or bias is None:
            return findings, info
        if not raw:
            add("empty_candidates",
                "draw records no candidate logits; there "
                "is nothing to sample from")
            return findings, info
        if policy.max_candidates is not None and \
                len(raw) > policy.max_candidates:
            add("candidate_capacity_exceeded",
                "draw records %d candidates, past the "
                "declared cap %d"
                % (len(raw), policy.max_candidates))
        if policy.vocab_size is not None:
            outside = [t for t in raw
                       if t >= policy.vocab_size]
            if outside:
                add("token_out_of_vocabulary",
                    "candidate token %d is outside the "
                    "declared vocabulary of %d"
                    % (min(outside), policy.vocab_size))
            if policy.require_full_vocabulary and \
                    set(raw) != set(range(policy.vocab_size)):
                add("incomplete_vocabulary",
                    "draw records %d of %d vocabulary "
                    "logits; missing candidates can hide "
                    "the true kept set"
                    % (len(raw), policy.vocab_size))
        if not _is_int(chosen_token) or chosen_token < 0:
            add("invalid_chosen_token",
                "chosen_token must be an integer >= 0")
            return findings, info
        if chosen_token not in raw:
            add("chosen_not_a_candidate",
                "chosen token %d has no recorded logit; "
                "it cannot have been sampled from this "
                "distribution" % chosen_token)

        adjusted = adjusted_logits(
            raw, counts, settings["presence_penalty"],
            settings["frequency_penalty"],
            settings["repetition_penalty"], bias)
        claimed_adjusted = extra.get("claimed_adjusted_logits")
        if claimed_adjusted is not None:
            claimed = self._normalise_map(
                claimed_adjusted, "claimed_adjusted_logits",
                add)
            if claimed is not None and (
                    set(claimed) != set(adjusted) or any(
                        not self._close(claimed[t],
                                        adjusted[t])
                        for t in adjusted
                        if t in claimed)):
                add("claimed_adjusted_logits_mismatch",
                    "claimed adjusted logits do not "
                    "recompute from the raw logits, counts, "
                    "penalties, and bias in the declared "
                    "order")
        banned = set(policy.banned_token_ids)
        live = {t: v for t, v in adjusted.items()
                if t not in banned}
        if not live:
            add("all_candidates_banned",
                "every candidate token is banned; the "
                "kept set is empty")
            return findings, info
        if chosen_token in banned:
            add("banned_token_chosen",
                "chosen token %d is banned by the policy"
                % chosen_token)

        if temperature == 0:
            probabilities = softmax_probabilities(live, 0)
            kept = [min(live, key=lambda t: (-live[t], t))]
            kept_mass = 1.0
        else:
            probabilities = softmax_probabilities(
                live, temperature)
            kept = kept_tokens(probabilities, top_k, top_p,
                               min_p)
            kept_mass = sum(probabilities[t] for t in kept)
        renormalised_probs = renormalised(probabilities, kept)
        draw_entropy = entropy(renormalised_probs)
        info.update({
            "kept": tuple(kept),
            "probabilities": tuple(
                (t, renormalised_probs[t]) for t in kept),
            "kept_mass": kept_mass,
            "entropy": draw_entropy,
            "top_probability":
                renormalised_probs.get(kept[0], 0.0)
                if kept else 0.0,
            "chosen_probability":
                renormalised_probs.get(chosen_token, 0.0),
        })
        if policy.max_entropy is not None and \
                draw_entropy > policy.max_entropy + \
                policy.claim_tolerance:
            add("entropy_exceeded",
                "renormalised entropy %.6f nats is past "
                "the declared cap %s"
                % (draw_entropy, policy.max_entropy))
        if chosen_token not in kept:
            if temperature == 0:
                add("greedy_choice_mismatch",
                    "greedy draw chose token %d, the "
                    "highest adjusted logit is token %d"
                    % (chosen_token, kept[0]))
            else:
                add("chosen_not_in_kept",
                    "chosen token %d is outside the kept "
                    "set %s the settings produce"
                    % (chosen_token, kept))

        claimed_kept = extra.get("claimed_kept")
        if claimed_kept is None:
            if policy.require_claimed_kept:
                add("missing_claimed_kept",
                    "draw carries no claimed kept set, "
                    "which this policy requires")
        elif not isinstance(claimed_kept, (list, tuple)) \
                or any(not _is_int(t) for t in claimed_kept):
            add("invalid_sampling_record",
                "claimed_kept must be a list of token ids")
        else:
            claimed_list = list(claimed_kept)
            if any(t in banned for t in claimed_list):
                add("banned_token_kept",
                    "claimed kept set %s contains a "
                    "banned token" % (claimed_list,))
            elif set(claimed_list) != set(kept) or \
                    len(claimed_list) != len(kept):
                add("claimed_kept_mismatch",
                    "claimed kept set %s does not "
                    "recompute; the settings keep %s"
                    % (claimed_list, kept))
            elif claimed_list != kept:
                add("claimed_kept_order_mismatch",
                    "claimed kept set %s is in the wrong "
                    "order; descending probability order "
                    "is %s" % (claimed_list, kept))

        claimed_probs = extra.get("claimed_probabilities")
        if claimed_probs is None:
            if policy.require_claimed_probabilities:
                add("missing_claimed_probabilities",
                    "draw carries no claimed probabilities, "
                    "which this policy requires")
        else:
            claimed = self._normalise_map(
                claimed_probs, "claimed_probabilities", add)
            if claimed is not None and (
                    set(claimed) != set(renormalised_probs)
                    or any(not self._close(
                        claimed[t], renormalised_probs[t])
                        for t in renormalised_probs
                        if t in claimed)):
                add("claimed_probabilities_mismatch",
                    "claimed probabilities do not "
                    "recompute as the renormalised kept "
                    "distribution")
        if extra.get("claimed_kept_mass") is not None and \
                not self._close(extra["claimed_kept_mass"],
                                kept_mass):
            add("claimed_kept_mass_mismatch",
                "claimed kept mass %s does not recompute; "
                "the kept set held %.6f of the mass "
                "before renormalisation"
                % (extra["claimed_kept_mass"], kept_mass))
        if extra.get("claimed_entropy") is not None and \
                not self._close(extra["claimed_entropy"],
                                draw_entropy):
            add("claimed_entropy_mismatch",
                "claimed entropy %s does not recompute; "
                "the renormalised entropy is %.6f nats"
                % (extra["claimed_entropy"], draw_entropy))

        uniform = extra.get("uniform")
        if uniform is None:
            if policy.require_uniform and temperature != 0:
                add("missing_uniform",
                    "draw carries no uniform variate, "
                    "which this policy requires for replay")
        elif not _is_number(uniform) or \
                not 0 <= uniform < 1:
            add("invalid_uniform",
                "uniform must be a number in [0, 1)")
        elif temperature != 0:
            replayed = inverse_cdf_choice(
                kept, renormalised_probs, uniform)
            if replayed != chosen_token:
                add("uniform_choice_mismatch",
                    "uniform %.6f falls in token %s's "
                    "interval, not chosen token %d; the "
                    "replay and the run have diverged"
                    % (uniform, replayed, chosen_token))

        if findings:
            return findings, info
        if seq is None:
            seq = {"draws": 0, "settings": pinned,
                   "finished": False, "ended": False}
            state["sequences"][sequence_id] = seq
        seq["draws"] += 1
        if policy.eos_token_id is not None and \
                chosen_token == policy.eos_token_id:
            seq["ended"] = True
        info["message"] = (
            "draw %d for %s accepted, kept %s"
            % (position, sequence_id, kept))
        return findings, info

    def verify_draw(self, at, sequence_id, position, logits,
                    chosen_token, temperature=1.0, top_p=1.0,
                    top_k=None, min_p=0.0,
                    presence_penalty=0.0,
                    frequency_penalty=0.0,
                    repetition_penalty=1.0, **extra):
        """Check one draw and accept it if it recomputes."""
        settings = {
            "temperature": temperature, "top_p": top_p,
            "top_k": top_k, "min_p": min_p,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "repetition_penalty": repetition_penalty,
        }
        return self._run(
            at,
            lambda state: self._evaluate_draw(
                state, at, sequence_id, position, logits,
                chosen_token, settings, extra),
            "draws", sequence_id=sequence_id)

    def audit_draw(self, at, sequence_id, position, logits,
                   chosen_token, temperature=1.0, top_p=1.0,
                   top_k=None, min_p=0.0,
                   presence_penalty=0.0,
                   frequency_penalty=0.0,
                   repetition_penalty=1.0, **extra):
        """Check one draw without advancing the sequence."""
        settings = {
            "temperature": temperature, "top_p": top_p,
            "top_k": top_k, "min_p": min_p,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "repetition_penalty": repetition_penalty,
        }
        return self._run(
            at,
            lambda state: self._evaluate_draw(
                state, at, sequence_id, position, logits,
                chosen_token, settings, extra),
            "draws", sequence_id=sequence_id, audit=True)

    def _evaluate_finish(self, state, at, sequence_id, extra):
        findings = []

        def add(kind, message):
            findings.append(SamplingFinding(
                kind, message, step_index=at,
                sequence_id=sequence_id
                if isinstance(sequence_id, str) else None))

        info = {}
        if not isinstance(sequence_id, str) \
                or not sequence_id:
            add("invalid_sampling_record",
                "sequence_id must be a non empty string")
            return findings, info
        seq = state["sequences"].get(sequence_id)
        if seq is None:
            add("unknown_sequence",
                "finish names sequence %s, which never "
                "drew" % sequence_id)
            return findings, info
        if seq["finished"]:
            add("sequence_finished",
                "sequence %s finished twice" % sequence_id)
        claimed = extra.get("claimed_draws")
        if claimed is not None and claimed != seq["draws"]:
            add("claimed_draws_mismatch",
                "claimed %s draws for sequence %s, the "
                "ledger recorded %d"
                % (claimed, sequence_id, seq["draws"]))
        if findings:
            return findings, info
        seq["finished"] = True
        info["message"] = (
            "sequence %s finished after %d draws"
            % (sequence_id, seq["draws"]))
        return findings, info

    def verify_finish(self, at, sequence_id, **extra):
        """Close a sequence and check its draw count."""
        return self._run(
            at,
            lambda state: self._evaluate_finish(
                state, at, sequence_id, extra),
            "finishes", sequence_id=sequence_id)

    def audit_finish(self, at, sequence_id, **extra):
        """Check a finish without closing the sequence."""
        return self._run(
            at,
            lambda state: self._evaluate_finish(
                state, at, sequence_id, extra),
            "finishes", sequence_id=sequence_id, audit=True)


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    nested = args.get("sampling")
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


_DRAW_KEYS = (
    "temperature", "top_p", "top_k", "min_p",
    "presence_penalty", "frequency_penalty",
    "repetition_penalty", "counts", "logit_bias",
    "uniform", "model_id", "claimed_kept",
    "claimed_probabilities", "claimed_adjusted_logits",
    "claimed_kept_mass", "claimed_entropy",
)


def check_sampling(source: Any,
                   policy: SamplingPolicy) -> SamplingReport:
    """Grade a recorded run against sampling rules."""
    ledger = SamplingLedger(policy)
    findings: list = []
    tools = {"sample_draw": "draw",
             "sample_finish": "finish"}
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = tools.get(tool, args.get("action"))
        if action not in ("draw", "finish"):
            continue
        at = args.get("at", args.get("step_index", index))
        try:
            if action == "draw":
                meta = {key: args[key] for key in _DRAW_KEYS
                        if key in args}
                decision = ledger.verify_draw(
                    at, args.get("sequence_id"),
                    args.get("position"), args.get("logits"),
                    args.get("chosen_token"), **meta)
            else:
                meta = {}
                if "claimed_draws" in args:
                    meta["claimed_draws"] = \
                        args["claimed_draws"]
                decision = ledger.verify_finish(
                    at, args.get("sequence_id"), **meta)
        except (ValueError, TypeError) as exc:
            findings.append(SamplingFinding(
                "invalid_sampling_record",
                "record %d is not a valid sampling "
                "record: %s" % (index, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(SamplingFinding(
                finding.kind, finding.message,
                step_index=index,
                sequence_id=finding.sequence_id,
                tool=tool, severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) \
        else "violation"
    sequences = ledger._state["sequences"]
    finished = sum(1 for s in sequences.values()
                   if s["finished"])
    return SamplingReport(
        verdict=verdict, findings=tuple(findings),
        records_checked=ledger.checked,
        records_accepted=ledger.accepted,
        records_rejected=ledger.rejected,
        draws=ledger.draws, finishes=ledger.finishes,
        sequences=len(sequences),
        live_sequences=len(sequences) - finished,
        finished_sequences=finished)


def sampling_contract(policy: SamplingPolicy,
                      name: str = "sampling-contracts",
                      severity: str = "error"
                      ) -> TrajectoryContract:
    """Package sampling grading as a contract."""
    def predicate(records):
        report = check_sampling(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("sampling contract broken at step %s "
                "[%s]: %s"
                % (first.step_index, first.kind,
                   first.message))
    return TrajectoryContract(name, predicate,
                              severity=severity)


_BASE_LOGITS = {0: 2.0, 1: 1.0, 2: 0.0, 3: -1.0}


def _seed_policy(**overrides):
    return SamplingPolicy(**overrides)


def _record(tool, at, **args):
    args["at"] = at
    return {"tool": tool, "args": args}


def _draw(at, chosen=0, sequence_id="a", position=0,
          logits=None, banned=(), claims=True, drop=(),
          **extra):
    """A draw record with claims recomputed to match.

    Planted cases override one claim or setting after
    the fact, so the planted break is the only break.
    """
    raw = dict(_BASE_LOGITS if logits is None else logits)
    args = {"sequence_id": sequence_id,
            "position": position, "logits": raw,
            "chosen_token": chosen}
    args.update(extra)
    if claims:
        counts = extra.get("counts") or {}
        counts = {_token_key(k): v
                  for k, v in counts.items()}
        bias = extra.get("logit_bias") or {}
        bias = {_token_key(k): v for k, v in bias.items()}
        numeric = {t: v for t, v in raw.items()
                   if _is_int(t) and _is_number(v)}
        adjusted = adjusted_logits(
            numeric, counts,
            extra.get("presence_penalty", 0.0),
            extra.get("frequency_penalty", 0.0),
            extra.get("repetition_penalty", 1.0)
            if _is_number(extra.get(
                "repetition_penalty", 1.0))
            and extra.get("repetition_penalty", 1.0) > 0
            else 1.0,
            bias)
        live = {t: v for t, v in adjusted.items()
                if t not in banned}
        temperature = extra.get("temperature", 1.0)
        if live and _is_number(temperature) \
                and temperature >= 0:
            if temperature == 0:
                kept = [min(live,
                            key=lambda t: (-live[t], t))]
                probs = {kept[0]: 1.0}
                mass = 1.0
            else:
                full = softmax_probabilities(
                    live, temperature)
                top_k = extra.get("top_k")
                if top_k is not None and (
                        not _is_int(top_k) or top_k < 1):
                    top_k = None
                top_p = extra.get("top_p", 1.0)
                if not _is_number(top_p) \
                        or not 0 < top_p <= 1:
                    top_p = 1.0
                min_p = extra.get("min_p", 0.0)
                if not _is_number(min_p) \
                        or not 0 <= min_p <= 1:
                    min_p = 0.0
                kept = kept_tokens(full, top_k, top_p,
                                   min_p)
                probs = renormalised(full, kept)
                mass = sum(full[t] for t in kept)
            args.setdefault("claimed_kept", list(kept))
            args.setdefault(
                "claimed_probabilities",
                {str(t): probs[t] for t in kept})
            args.setdefault("claimed_kept_mass", mass)
            args.setdefault("claimed_entropy",
                            entropy(probs))
            args.setdefault(
                "claimed_adjusted_logits",
                {str(t): adjusted[t] for t in adjusted})
    for name in drop:
        args.pop(name, None)
    return _record("sample_draw", at, **args)


def _finish(at, sequence_id="a", **extra):
    return _record("sample_finish", at,
                   sequence_id=sequence_id, **extra)


def seeded_sampling_cases() -> list:
    """Planted sampling breaks and clean near misses.

    Each entry carries records, the policy to grade them
    under, whether a break was planted, and the finding
    kind expected for planted breaks. Base logits are
    2, 1, 0, -1 over tokens 0 to 3, so at temperature
    one the probabilities are about 0.644, 0.237, 0.087,
    and 0.032.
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

    full = softmax_probabilities(_BASE_LOGITS, 1.0)
    planted("nucleus-keeps-one-tail-token",
            "claimed_kept_mismatch",
            [_draw(0, top_p=0.64, claimed_kept=[0, 1])])
    planted("nucleus-stops-one-token-early",
            "claimed_kept_mismatch",
            [_draw(0, top_p=0.9, claimed_kept=[0, 1])])
    planted("chosen-outside-the-nucleus",
            "chosen_not_in_kept",
            [_draw(0, chosen=1, top_p=0.64)])
    planted("top-k-keeps-an-extra-token",
            "claimed_kept_mismatch",
            [_draw(0, top_k=2, claimed_kept=[0, 1, 2])])
    planted("min-p-threshold-against-renormalised-top",
            "claimed_kept_mismatch",
            [_draw(0, min_p=0.2, claimed_kept=[0, 1, 2])])
    planted("greedy-picks-the-second-token",
            "greedy_choice_mismatch",
            [_draw(0, chosen=1, temperature=0.0)])
    planted("greedy-where-policy-forbids-it",
            "greedy_not_allowed",
            [_draw(0, temperature=0.0)],
            _seed_policy(allow_greedy=False))
    planted("temperature-past-the-cap",
            "temperature_out_of_bounds",
            [_draw(0, temperature=3.0)])
    planted("temperature-below-the-floor",
            "temperature_out_of_bounds",
            [_draw(0, temperature=0.2)],
            _seed_policy(min_temperature=0.5))
    planted("top-p-of-zero", "invalid_top_p",
            [_draw(0, top_p=0.0)])
    planted("top-k-of-zero", "invalid_top_k",
            [_draw(0, top_k=0)])
    planted("min-p-past-one", "invalid_min_p",
            [_draw(0, min_p=1.5)])
    planted("repetition-penalty-of-zero",
            "invalid_repetition_penalty",
            [_draw(0, repetition_penalty=0.0)])
    planted("probabilities-not-renormalised",
            "claimed_probabilities_mismatch",
            [_draw(0, top_p=0.8,
                   claimed_probabilities={
                       "0": full[0], "1": full[1]})])
    planted("kept-set-in-the-wrong-order",
            "claimed_kept_order_mismatch",
            [_draw(0, top_p=0.8, claimed_kept=[1, 0])])
    planted("kept-mass-inflated",
            "claimed_kept_mass_mismatch",
            [_draw(0, top_p=0.8, claimed_kept_mass=0.99)])
    planted("entropy-understated",
            "claimed_entropy_mismatch",
            [_draw(0, claimed_entropy=0.1)])
    planted("uniform-falls-in-another-interval",
            "uniform_choice_mismatch",
            [_draw(0, top_p=0.8, uniform=0.9)])
    planted("uniform-at-one", "invalid_uniform",
            [_draw(0, uniform=1.0)])
    planted("uniform-missing-where-required",
            "missing_uniform", [_draw(0)],
            _seed_policy(require_uniform=True))
    planted("claimed-kept-missing-where-required",
            "missing_claimed_kept",
            [_draw(0, drop=("claimed_kept",))],
            _seed_policy(require_claimed_kept=True))
    planted("claimed-probabilities-missing-where-required",
            "missing_claimed_probabilities",
            [_draw(0, drop=("claimed_probabilities",))],
            _seed_policy(
                require_claimed_probabilities=True))
    planted("banned-token-in-the-kept-set",
            "banned_token_kept",
            [_draw(0, banned=(3,),
                   claimed_kept=[0, 1, 2, 3])],
            _seed_policy(banned_token_ids=(3,)))
    planted("banned-token-chosen", "banned_token_chosen",
            [_draw(0, chosen=1, banned=(1,))],
            _seed_policy(banned_token_ids=(1,)))
    planted("every-candidate-banned",
            "all_candidates_banned",
            [_draw(0, banned=(0, 1, 2, 3), claims=False)],
            _seed_policy(banned_token_ids=(0, 1, 2, 3)))
    planted("settings-changed-mid-sequence",
            "settings_changed",
            [_draw(0),
             _draw(1, position=1, temperature=0.5)])
    planted("model-differs-from-the-pin",
            "model_mismatch",
            [_draw(0, model_id="other-model")],
            _seed_policy(pinned_model_id="pinned-model"))
    planted("first-draw-at-position-one", "position_gap",
            [_draw(0, position=1)])
    planted("draw-after-finish", "sequence_finished",
            [_draw(0), _finish(1, claimed_draws=1),
             _draw(2, position=1)])
    planted("draw-after-end-of-sequence", "draw_after_eos",
            [_draw(0, chosen=3),
             _draw(1, position=1)],
            _seed_policy(eos_token_id=3))
    planted("finish-for-unknown-sequence",
            "unknown_sequence", [_finish(0)])
    planted("finish-twice", "sequence_finished",
            [_draw(0), _finish(1), _finish(2)])
    planted("finish-claims-the-wrong-draw-count",
            "claimed_draws_mismatch",
            [_draw(0), _finish(1, claimed_draws=5)])
    planted("chosen-token-has-no-logit",
            "chosen_not_a_candidate",
            [_draw(0, chosen=9)])
    planted("no-candidate-logits", "empty_candidates",
            [_draw(0, logits={}, claims=False)])
    planted("candidate-outside-the-vocabulary",
            "token_out_of_vocabulary",
            [_draw(0, logits={0: 2.0, 1: 1.0, 2: 0.0,
                              3: -1.0, 4: 5.0})],
            _seed_policy(vocab_size=4))
    planted("vocabulary-recorded-in-part",
            "incomplete_vocabulary", [_draw(0)],
            _seed_policy(vocab_size=8,
                         require_full_vocabulary=True))
    planted("candidate-list-past-the-cap",
            "candidate_capacity_exceeded", [_draw(0)],
            _seed_policy(max_candidates=3))
    planted("sequence-past-the-draw-cap",
            "draw_capacity_exceeded",
            [_draw(0), _draw(1, position=1)],
            _seed_policy(max_draws_per_sequence=1))
    planted("entropy-past-the-cap", "entropy_exceeded",
            [_draw(0)], _seed_policy(max_entropy=0.1))
    planted("adjusted-logits-ignore-the-penalties",
            "claimed_adjusted_logits_mismatch",
            [_draw(0, chosen=1, counts={0: 2},
                   presence_penalty=1.0,
                   frequency_penalty=0.5,
                   repetition_penalty=2.0,
                   logit_bias={1: 0.3},
                   claimed_adjusted_logits={
                       str(t): v for t, v in
                       _BASE_LOGITS.items()})])
    planted("step-clock-runs-backwards", "step_regression",
            [_draw(1), _draw(0, position=1)])
    planted("same-token-twice-in-logits", "duplicate_token",
            [_draw(0, logits={"0": 2.0, 0: 1.0, 1: 0.0},
                   claims=False)])
    planted("infinite-logit", "invalid_sampling_record",
            [_draw(0, logits={0: float("inf"), 1: 1.0},
                   claims=False)])

    clean("nucleus-exactly-at-the-mass-bound",
          [_draw(0, top_p=full[0]), _finish(1,
                                           claimed_draws=1)])
    clean("nucleus-just-past-the-mass-bound",
          [_draw(0, top_p=full[0] + 1e-9)])
    clean("top-k-of-one", [_draw(0, top_k=1)])
    clean("min-p-exactly-at-the-ratio",
          [_draw(0, min_p=full[1] / full[0])])
    clean("greedy-tie-goes-to-the-lowest-id",
          [_draw(0, temperature=0.0,
                 logits={0: 1.0, 1: 1.0, 2: 0.0})])
    clean("sharper-temperature-narrows-the-nucleus",
          [_draw(0, temperature=0.5, top_p=0.86)])
    clean("penalties-flip-the-winner",
          [_draw(0, chosen=1, counts={0: 2},
                 presence_penalty=1.0,
                 frequency_penalty=0.5,
                 repetition_penalty=2.0,
                 logit_bias={1: 0.3})])
    clean("banned-top-token-removed-before-softmax",
          [_draw(0, chosen=1, banned=(0,))],
          _seed_policy(banned_token_ids=(0,)))
    kept_mass = full[0] + full[1]
    clean("uniform-on-the-boundary-goes-to-next-token",
          [_draw(0, chosen=1, top_p=0.8,
                 uniform=full[0] / kept_mass)])
    clean("two-draws-same-settings-then-finish",
          [_draw(0), _draw(1, position=1, chosen=1),
           _finish(2, claimed_draws=2)])
    clean("end-of-sequence-then-finish",
          [_draw(0, chosen=3), _finish(1, claimed_draws=1)],
          _seed_policy(eos_token_id=3))
    clean("full-vocabulary-recorded", [_draw(0)],
          _seed_policy(vocab_size=4,
                       require_full_vocabulary=True))
    clean("settings-change-where-policy-allows-it",
          [_draw(0),
           _draw(1, position=1, temperature=0.5)],
          _seed_policy(pin_settings=False))
    clean("string-token-keys-from-json",
          [_draw(0, logits={"0": 2.0, "1": 1.0,
                            "2": 0.0, "3": -1.0},
                 claims=False,
                 claimed_kept=[0, 1, 2, 3])])
    return cases


def evaluate_sampling(cases: Optional[list] = None) -> dict:
    cases = seeded_sampling_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_sampling(entry["records"],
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
            "false_positives": false_positives,
            "clean": clean}
