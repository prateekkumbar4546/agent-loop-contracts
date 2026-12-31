"""Beam search contracts.

Beam search keeps a fixed number of partial hypotheses
alive, expands each by one token, and prunes the
expansions back to the beam width by cumulative log
probability. Finished hypotheses, the ones that emitted
the end of sequence token, are set aside and the winner
is picked at the end, usually after a length penalty
normalises the cumulative score so short hypotheses do
not win by saying less. Every step of that is arithmetic
on recorded scores, and every step has a quiet failure
mode. A kept beam whose cumulative score is not its
parent score plus the token log probability was scored
by something other than the model. A beam kept over a
higher scoring expansion that was recorded and dropped
means the pruning did not rank what it claims to rank.
A beam that shrinks below the declared width while
recorded expansions remain throws away search the owner
paid for. Two beams carrying the same tokens are one
hypothesis counted twice. An end of sequence token kept
before the declared minimum length, or a repeated ngram
kept under a no repeat rule, means the masks were not
applied. A finished hypothesis selected over a better
length normalised score, or a search declared finished
while a live beam could still beat the winner, reports
a winner the search never proved.

The mechanism here is a per step expansion record
checked against a declared policy. A policy declares
the beam width, and optionally the length penalty
exponent, the end of sequence token, the vocabulary
size, minimum and maximum length, a no repeat ngram
size, and a model version pin. A step records the
parent beams, the candidate expansions considered, and
the beams kept. Kept beams must be the top beam width
candidates by cumulative score, ties broken by parent
index then token id, in that order, with cumulative
scores that recompute from parent plus token. The
declared selection semantics are exactly that: the top
beam width candidates overall are selected, end of
sequence selections move to the finished pool and do
not refill the beam that step, and the next step on
the same search must expand exactly the live beams the
last accepted step kept.

Finishing is checked too. A finish record names the
finished hypotheses, any live beams left, and which
finished hypothesis was selected. Claimed normalised
scores are recomputed as cumulative score over length
to the declared exponent, length counting every token
including end of sequence, and the selection must be
the best normalised score, ties to the lowest index.
With ``require_optimal_finish`` declared, which needs
a maximum length, the finish is also refused while a
live beam could still beat the winner. Future token
log probabilities are at most zero, so a live beam's
cumulative score can only fall, and its best possible
normalised score is its current cumulative score over
the maximum length to the exponent. If that optimistic
bound beats the winner, stopping was premature, however
the search would actually have gone.

``BeamPolicy`` declares the shape. The beam width is
required, because pruning is meaningless without the
width its owner chose. The other switches are declared
or not judged. Policies serialise with ``to_dict`` and
``from_dict``, unknown fields rejected, fingerprint
verified against contents.

``BeamLedger`` is the live gate. ``verify_step`` and
``verify_finish`` check one record and either accept
it, advancing the search state, or refuse it naming
every break found. ``audit_step`` and ``audit_finish``
run the same checks without mutating anything.
Refusals mutate nothing except the checked and
rejected counters, totals count accepted records only,
and the step clock only moves forward.

``check_beam`` grades a recorded run, trace, or record
list after the fact. Records name ``beam_step`` or
``beam_finish``, or carry an ``action`` of step or
finish in ``args``, nested under ``args["beam"]`` or
flat. Findings name the failure, and ``beam_contract``
packages the grading as a trajectory contract.

Honest limits. These contracts grade recorded token
ids and scores, not logits. A step whose parents,
candidates, and kept beams are internally consistent
passes even if the candidate pool was truncated before
recording, because an expansion nobody recorded cannot
be ranked; the top beam width rule is judged over the
recorded pool. The declared selection semantics are
one coherent variant, not every serving stack: stacks
that refill the beam after an end of sequence
selection, rank finished hypotheses into the same top
k, or prune by a score threshold will not match this
shape and should not be graded as if they declared it.
The length penalty here is cumulative score over
length to the exponent; other normalisations in use
are different formulas and would need their own
declared shape. The premature finish bound is an
optimistic bound, so it can refuse a finish that would
in fact have kept its winner; it proves stopping was
safe, it does not prove stopping was wrong about the
eventual text. Nothing here judges whether beam
search was the right decoder, or whether the winning
text is good.
"""

from __future__ import annotations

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


@dataclass(frozen=True)
class BeamPolicy:
    """The declared beam search shape.

    ``beam_width`` is how many candidates each step
    selects. ``length_penalty_alpha`` normalises a
    finished cumulative score by length to that
    exponent; zero ranks by raw cumulative score.
    ``eos_token`` sends selections carrying it to the
    finished pool. ``vocab_size`` bounds token ids.
    ``min_length`` refuses an end of sequence selection
    that would finish shorter, ``max_length`` bounds
    every hypothesis. ``no_repeat_ngram_size`` refuses
    a kept beam that completes an ngram already in its
    parent. ``model_version`` pins the version every
    record must name. ``require_optimal_finish``
    refuses a finish a live beam could still beat
    under the optimistic bound, and needs
    ``max_length`` for that bound to exist.
    ``claim_tolerance`` is how far a recorded score may
    sit from the recomputed score.
    """

    beam_width: int
    length_penalty_alpha: float = 0.0
    eos_token: Optional[int] = None
    vocab_size: Optional[int] = None
    min_length: int = 0
    max_length: Optional[int] = None
    no_repeat_ngram_size: Optional[int] = None
    model_version: Optional[str] = None
    require_optimal_finish: bool = False
    claim_tolerance: float = 1e-6

    def __post_init__(self):
        if not _is_int(self.beam_width) or self.beam_width < 1:
            raise ValueError(
                "beam_width must be an integer >= 1")
        if not _is_number(self.length_penalty_alpha) \
                or self.length_penalty_alpha < 0:
            raise ValueError(
                "length_penalty_alpha must be a number "
                ">= 0")
        if self.eos_token is not None and (
                not _is_int(self.eos_token)
                or self.eos_token < 0):
            raise ValueError(
                "eos_token must be an integer >= 0 or None")
        if self.vocab_size is not None and (
                not _is_int(self.vocab_size)
                or self.vocab_size < 1):
            raise ValueError(
                "vocab_size must be an integer >= 1 or None")
        if self.eos_token is not None \
                and self.vocab_size is not None \
                and self.eos_token >= self.vocab_size:
            raise ValueError(
                "eos_token must sit inside vocab_size")
        if not _is_int(self.min_length) or self.min_length < 0:
            raise ValueError(
                "min_length must be an integer >= 0")
        if self.max_length is not None and (
                not _is_int(self.max_length)
                or self.max_length < 1):
            raise ValueError(
                "max_length must be an integer >= 1 or None")
        if self.max_length is not None \
                and self.min_length > self.max_length:
            raise ValueError(
                "min_length cannot exceed max_length")
        if self.no_repeat_ngram_size is not None and (
                not _is_int(self.no_repeat_ngram_size)
                or self.no_repeat_ngram_size < 1):
            raise ValueError(
                "no_repeat_ngram_size must be an integer "
                ">= 1 or None")
        if self.model_version is not None and (
                not isinstance(self.model_version, str)
                or not self.model_version):
            raise ValueError(
                "model_version must be a non-empty string "
                "or None")
        if not isinstance(self.require_optimal_finish, bool):
            raise ValueError(
                "require_optimal_finish must be a bool")
        if self.require_optimal_finish \
                and self.max_length is None:
            raise ValueError(
                "require_optimal_finish needs max_length; "
                "without it a live beam has no finite "
                "optimistic bound")
        if not _is_number(self.claim_tolerance) \
                or self.claim_tolerance < 0:
            raise ValueError(
                "claim_tolerance must be a number >= 0")

    def normalised_score(self, cum_logprob: float,
                         length: int) -> float:
        if length < 1:
            return float(cum_logprob)
        return cum_logprob / (
            length ** self.length_penalty_alpha)

    def optimistic_bound(self, cum_logprob: float) -> float:
        """Best normalised score a live beam can reach.

        Future log probabilities are at most zero and
        the final length is at most the maximum, so the
        bound is the current cumulative score over the
        maximum length to the exponent.
        """
        if self.max_length is None:
            return float(cum_logprob)
        return cum_logprob / (
            self.max_length ** self.length_penalty_alpha)

    def _contents(self) -> dict:
        return {
            "beam_width": self.beam_width,
            "length_penalty_alpha":
                self.length_penalty_alpha,
            "eos_token": self.eos_token,
            "vocab_size": self.vocab_size,
            "min_length": self.min_length,
            "max_length": self.max_length,
            "no_repeat_ngram_size":
                self.no_repeat_ngram_size,
            "model_version": self.model_version,
            "require_optimal_finish":
                self.require_optimal_finish,
            "claim_tolerance": self.claim_tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "BeamPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(beam_width=1)._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        if "beam_width" not in data:
            raise ValueError("policy needs beam_width")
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
class BeamFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    search_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "search_id": self.search_id,
                "tool": self.tool, "severity": self.severity}


@dataclass(frozen=True)
class BeamDecision:
    """The verdict for one step or finish record."""

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    search_id: Optional[str] = None
    parents: int = 0
    candidates: int = 0
    kept: int = 0
    live: int = 0
    finished: int = 0
    best_kept_score: Optional[float] = None
    selected_score: Optional[float] = None
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "findings": [f.to_dict() for f in self.findings],
                "search_id": self.search_id,
                "parents": self.parents,
                "candidates": self.candidates,
                "kept": self.kept, "live": self.live,
                "finished": self.finished,
                "best_kept_score": self.best_kept_score,
                "selected_score": self.selected_score,
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected}


@dataclass
class BeamReport:
    verdict: str
    findings: tuple = ()
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    searches_finished: int = 0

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
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected,
                "searches_finished": self.searches_finished}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "records checked: %d, accepted: %d, "
            "rejected: %d" % (self.records_checked,
                               self.records_accepted,
                               self.records_rejected),
            "searches finished: %d"
            % self.searches_finished,
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


def _rows(value: Any, label: str) -> list:
    if isinstance(value, (str, bytes)) or value is None:
        raise ValueError("%s must be a list" % label)
    try:
        rows = list(value)
    except TypeError:
        raise ValueError("%s must be a list" % label)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(
                "%s entries must be dicts" % label)
    return rows


def _tokens(row: dict, label: str) -> tuple:
    value = row.get("tokens")
    if isinstance(value, (str, bytes)) or value is None:
        raise ValueError(
            "%s tokens must be a list of token ids" % label)
    try:
        return tuple(value)
    except TypeError:
        raise ValueError(
            "%s tokens must be a list of token ids" % label)


class BeamLedger:
    """The live gate for beam search records.

    Every method takes the current step index as ``at``;
    the clock only moves forward. Each search carries
    the live beams its next step must expand and the
    finished pool its finish record must name, set by
    the last accepted step. A finished search refuses
    further records.
    """

    def __init__(self, policy: BeamPolicy):
        if not isinstance(policy, BeamPolicy):
            raise ValueError("policy must be a BeamPolicy")
        self.policy = policy
        self._searches: dict = {}
        self._seen: set = set()
        self._last_step: Optional[int] = None
        self.checked = 0
        self.accepted = 0
        self.rejected = 0
        self.searches_finished = 0

    def _decision(self, allowed, kind, message, **kw):
        return BeamDecision(
            allowed=allowed, kind=kind, message=message,
            records_checked=self.checked,
            records_accepted=self.accepted,
            records_rejected=self.rejected, **kw)

    def _check_tokens(self, add, label, tokens):
        policy = self.policy
        for token in tokens:
            if not _is_int(token) or token < 0:
                add("invalid_token",
                    "%s carries token %r; token ids must "
                    "be integers >= 0" % (label, token))
            elif policy.vocab_size is not None \
                    and token >= policy.vocab_size:
                add("token_out_of_vocab",
                    "%s carries token %d outside the "
                    "declared vocabulary of %d"
                    % (label, token, policy.vocab_size))

    def _evaluate_step(self, search_id, at, parents,
                       candidates, kept, model_version):
        policy = self.policy
        tol = policy.claim_tolerance
        findings = []

        def add(kind, message):
            findings.append(BeamFinding(
                kind, message, step_index=at,
                search_id=search_id))

        parents = _rows(parents, "parents")
        candidates = _rows(candidates, "candidates")
        kept = _rows(kept, "kept")
        stats = {"parents": len(parents),
                 "candidates": len(candidates),
                 "kept": len(kept), "live": 0,
                 "finished": 0, "best_kept_score": None,
                 "live_beams": [], "finished_beams": []}

        search = self._searches.get(search_id)
        if search is not None and search["done"]:
            add("search_finished",
                "step on search %r after it finished; a "
                "finished search takes no further steps"
                % search_id)
        if policy.model_version is not None \
                and model_version != policy.model_version:
            add("model_version_mismatch",
                "step names model version %r against the "
                "declared %r"
                % (model_version, policy.model_version))

        parent_tokens = []
        parent_scores = []
        for index, row in enumerate(parents):
            tokens = _tokens(row, "parent %d" % index)
            parent_tokens.append(tokens)
            self._check_tokens(
                add, "parent %d" % index, tokens)
            score = row.get("cum_logprob")
            if not _is_number(score):
                add("invalid_cum_logprob",
                    "parent %d claims cum_logprob %r; it "
                    "must be a finite number"
                    % (index, score))
                score = 0.0
            elif score > tol:
                add("positive_cum_logprob",
                    "parent %d claims cum_logprob %.6f; a "
                    "sum of log probabilities cannot "
                    "exceed zero" % (index, score))
            parent_scores.append(float(score))
            if policy.eos_token is not None \
                    and policy.eos_token in tokens:
                add("finished_parent_expanded",
                    "parent %d %r already carries the end "
                    "of sequence token; finished beams "
                    "are not expanded"
                    % (index, list(tokens)))
        if not parents:
            add("no_parents",
                "step expands no parents; a beam step "
                "needs at least one live beam")
        if len(parents) > policy.beam_width:
            add("beam_width_exceeded",
                "step expands %d parents against a "
                "declared beam width of %d"
                % (len(parents), policy.beam_width))
        if len(set(parent_tokens)) != len(parent_tokens):
            add("duplicate_parent",
                "two parents carry the same tokens; one "
                "hypothesis is counted twice in the beam")
        lengths = {len(t) for t in parent_tokens}
        if len(lengths) > 1:
            add("parent_length_mismatch",
                "parents sit at lengths %r; beams "
                "expanded together have taken the same "
                "number of steps" % sorted(lengths))
        parent_length = lengths.pop() if lengths else 0
        if policy.max_length is not None \
                and parent_length + 1 > policy.max_length:
            add("max_length_exceeded",
                "step would grow beams to length %d past "
                "the declared maximum of %d"
                % (parent_length + 1, policy.max_length))
        if search is not None and not search["done"]:
            expected = search["live"]
            actual = list(zip(parent_tokens, parent_scores))
            if len(actual) != len(expected) or any(
                    a[0] != e[0]
                    or abs(a[1] - e[1]) > tol
                    for a, e in zip(actual, expected)):
                add("parent_continuity_mismatch",
                    "step expands %r but the last accepted "
                    "step kept live beams %r; beams cannot "
                    "appear, vanish, or change score "
                    "between steps"
                    % ([list(t) for t in parent_tokens],
                       [list(t) for t, _ in expected]))

        candidate_scores = {}
        for index, row in enumerate(candidates):
            parent = row.get("parent")
            token = row.get("token")
            logprob = row.get("logprob")
            if not _is_int(parent) \
                    or not 0 <= parent < len(parents):
                add("invalid_candidate_parent",
                    "candidate %d names parent %r; it must "
                    "index one of the %d parents"
                    % (index, parent, len(parents)))
                continue
            self._check_tokens(
                add, "candidate %d" % index, (token,))
            if not _is_number(logprob):
                add("invalid_logprob",
                    "candidate %d claims logprob %r; it "
                    "must be a finite number"
                    % (index, logprob))
                continue
            if logprob > tol:
                add("positive_logprob",
                    "candidate %d claims logprob %.6f; a "
                    "log probability cannot exceed zero"
                    % (index, logprob))
            key = (parent, token)
            if key in candidate_scores:
                add("duplicate_candidate",
                    "candidate %r is recorded twice; one "
                    "expansion cannot be ranked twice"
                    % (key,))
                continue
            candidate_scores[key] = (
                parent_scores[parent] + float(logprob))
        if not candidates:
            add("no_candidates",
                "step records no candidate expansions; "
                "pruning cannot be judged over an empty "
                "pool")

        ranked = sorted(
            candidate_scores.items(),
            key=lambda item: (-item[1], item[0][0],
                              item[0][1]
                              if _is_int(item[0][1]) else -1))
        expected_kept = [key for key, _ in
                         ranked[:policy.beam_width]]

        kept_keys = []
        kept_scores = []
        for index, row in enumerate(kept):
            parent = row.get("parent")
            token = row.get("token")
            key = (parent, token)
            kept_keys.append(key)
            if key not in candidate_scores:
                add("kept_not_candidate",
                    "kept beam %d %r was never a recorded "
                    "candidate; kept beams come from the "
                    "expansion pool" % (index, key))
                kept_scores.append(None)
                continue
            score = candidate_scores[key]
            kept_scores.append(score)
            claimed = row.get("cum_logprob")
            if claimed is not None and (
                    not _is_number(claimed)
                    or abs(claimed - score) > tol):
                add("cum_logprob_mismatch",
                    "kept beam %d claims cum_logprob %r; "
                    "parent score plus token log "
                    "probability gives %.6f"
                    % (index, claimed, score))
            tokens = parent_tokens[parent] + (token,)
            if row.get("tokens") is not None:
                claimed_tokens = _tokens(
                    row, "kept beam %d" % index)
                if claimed_tokens != tokens:
                    add("kept_tokens_mismatch",
                        "kept beam %d claims tokens %r; "
                        "its parent plus its token gives "
                        "%r" % (index,
                                list(claimed_tokens),
                                list(tokens)))
            is_eos = (policy.eos_token is not None
                      and token == policy.eos_token)
            if row.get("finished") is not None \
                    and bool(row["finished"]) != is_eos:
                add("finished_flag_mismatch",
                    "kept beam %d claims finished %r; "
                    "only an end of sequence selection "
                    "finishes" % (index, row["finished"]))
            if is_eos and len(tokens) < policy.min_length:
                add("eos_before_min_length",
                    "kept beam %d finishes at length %d "
                    "below the declared minimum of %d; "
                    "the end of sequence mask was not "
                    "applied" % (index, len(tokens),
                                 policy.min_length))
            size = policy.no_repeat_ngram_size
            if size is not None and len(tokens) >= size:
                gram = tokens[-size:]
                earlier = [tokens[i:i + size] for i in
                           range(len(tokens) - size)]
                if gram in earlier:
                    add("repeated_ngram_kept",
                        "kept beam %d completes ngram %r "
                        "already present in its parent "
                        "under a no repeat %d gram rule"
                        % (index, list(gram), size))
            if is_eos:
                stats["finished_beams"].append(
                    (tokens, score))
            else:
                stats["live_beams"].append((tokens, score))
        if not kept:
            add("no_kept_beams",
                "step keeps no beams; pruning to nothing "
                "ends the search without a winner")
        if len(kept) > policy.beam_width:
            add("beam_width_exceeded",
                "step keeps %d beams against a declared "
                "beam width of %d"
                % (len(kept), policy.beam_width))
        kept_token_sets = [
            parent_tokens[p] + (t,)
            for p, t in kept_keys
            if _is_int(p) and 0 <= p < len(parents)]
        if len(set(kept_token_sets)) != len(kept_token_sets):
            add("duplicate_hypothesis",
                "two kept beams carry the same tokens; "
                "one hypothesis is counted twice")
        if kept_keys != expected_kept:
            if len(kept_keys) < len(expected_kept) \
                    and kept_keys == expected_kept[
                        :len(kept_keys)]:
                add("beam_underfilled",
                    "step keeps %d beams while %d recorded "
                    "candidates could fill the declared "
                    "width of %d; search the owner paid "
                    "for was thrown away"
                    % (len(kept_keys), len(ranked),
                       policy.beam_width))
            elif len(kept) <= policy.beam_width:
                add("kept_not_top_k",
                    "kept beams %r are not the top %d "
                    "recorded candidates %r by cumulative "
                    "score; pruning did not rank what it "
                    "claims to rank"
                    % (kept_keys, policy.beam_width,
                       expected_kept))
        order = [(key, score) for key, score in
                 zip(kept_keys, kept_scores)
                 if score is not None]
        if order != sorted(
                order,
                key=lambda item: (-item[1], item[0][0],
                                  item[0][1]
                                  if _is_int(item[0][1])
                                  else -1)):
            add("kept_not_sorted",
                "kept beams are not in descending "
                "cumulative score order; the first beam "
                "is not the best beam")
        stats["live"] = len(stats["live_beams"])
        stats["finished"] = len(stats["finished_beams"])
        scores = [s for s in kept_scores if s is not None]
        stats["best_kept_score"] = (
            max(scores) if scores else None)
        return findings, stats

    def _evaluate_finish(self, search_id, at, finished,
                         selected_index, live,
                         claimed_selected_score,
                         model_version):
        policy = self.policy
        tol = policy.claim_tolerance
        findings = []

        def add(kind, message):
            findings.append(BeamFinding(
                kind, message, step_index=at,
                search_id=search_id))

        finished = _rows(finished, "finished")
        live = _rows(live, "live") if live is not None else []
        stats = {"parents": 0, "candidates": 0, "kept": 0,
                 "live": len(live),
                 "finished": len(finished),
                 "best_kept_score": None,
                 "selected_score": None,
                 "live_beams": [], "finished_beams": []}

        search = self._searches.get(search_id)
        if search is not None and search["done"]:
            add("search_finished",
                "finish on search %r after it finished"
                % search_id)
        if policy.model_version is not None \
                and model_version != policy.model_version:
            add("model_version_mismatch",
                "finish names model version %r against "
                "the declared %r"
                % (model_version, policy.model_version))
        if not finished:
            add("no_finished_hypothesis",
                "finish names no finished hypothesis; "
                "there is no winner to select")

        normalised = []
        for index, row in enumerate(finished):
            tokens = _tokens(row, "finished %d" % index)
            self._check_tokens(
                add, "finished %d" % index, tokens)
            score = row.get("cum_logprob")
            if not _is_number(score):
                add("invalid_cum_logprob",
                    "finished %d claims cum_logprob %r"
                    % (index, score))
                score = 0.0
            elif score > tol:
                add("positive_cum_logprob",
                    "finished %d claims cum_logprob %.6f; "
                    "a sum of log probabilities cannot "
                    "exceed zero" % (index, score))
            score = float(score)
            value = policy.normalised_score(
                score, len(tokens))
            normalised.append(value)
            stats["finished_beams"].append((tokens, score))
            claimed = row.get("claimed_score")
            if claimed is not None and (
                    not _is_number(claimed)
                    or abs(claimed - value) > tol):
                add("claimed_score_mismatch",
                    "finished %d claims normalised score "
                    "%r; cumulative score over length to "
                    "the declared exponent gives %.6f"
                    % (index, claimed, value))
            truncated = bool(row.get("truncated", False))
            if policy.eos_token is not None and not truncated:
                if not tokens \
                        or tokens[-1] != policy.eos_token:
                    add("finished_without_eos",
                        "finished %d %r does not end with "
                        "the end of sequence token and is "
                        "not marked truncated"
                        % (index, list(tokens)))
                elif policy.eos_token in tokens[:-1]:
                    add("eos_not_last",
                        "finished %d carries tokens after "
                        "the end of sequence token" % index)
            if truncated and policy.max_length is not None \
                    and len(tokens) != policy.max_length:
                add("truncated_before_max_length",
                    "finished %d is marked truncated at "
                    "length %d against a declared maximum "
                    "of %d" % (index, len(tokens),
                               policy.max_length))
            if len(tokens) < policy.min_length:
                add("finished_below_min_length",
                    "finished %d sits at length %d below "
                    "the declared minimum of %d"
                    % (index, len(tokens),
                       policy.min_length))
            if policy.max_length is not None \
                    and len(tokens) > policy.max_length:
                add("max_length_exceeded",
                    "finished %d sits at length %d past "
                    "the declared maximum of %d"
                    % (index, len(tokens),
                       policy.max_length))
        token_sets = [t for t, _ in stats["finished_beams"]]
        if len(set(token_sets)) != len(token_sets):
            add("duplicate_hypothesis",
                "two finished hypotheses carry the same "
                "tokens; one hypothesis is counted twice")

        live_beams = []
        for index, row in enumerate(live):
            tokens = _tokens(row, "live %d" % index)
            self._check_tokens(add, "live %d" % index, tokens)
            score = row.get("cum_logprob")
            if not _is_number(score):
                add("invalid_cum_logprob",
                    "live %d claims cum_logprob %r"
                    % (index, score))
                score = 0.0
            live_beams.append((tokens, float(score)))
        stats["live_beams"] = live_beams

        if search is not None and not search["done"] \
                and search["seen_step"]:
            expected = search["finished"]
            actual = stats["finished_beams"]
            if len(actual) != len(expected) or any(
                    a[0] != e[0]
                    or abs(a[1] - e[1]) > tol
                    for a, e in zip(actual, expected)):
                add("finished_pool_mismatch",
                    "finish names finished hypotheses %r "
                    "but accepted steps set aside %r; "
                    "finished beams cannot appear or "
                    "vanish at selection"
                    % ([list(t) for t, _ in actual],
                       [list(t) for t, _ in expected]))
            expected_live = search["live"]
            if len(live_beams) != len(expected_live) or any(
                    a[0] != e[0]
                    or abs(a[1] - e[1]) > tol
                    for a, e in zip(live_beams,
                                    expected_live)):
                add("live_pool_mismatch",
                    "finish names live beams %r but the "
                    "last accepted step kept %r"
                    % ([list(t) for t, _ in live_beams],
                       [list(t) for t, _ in expected_live]))

        best = None
        if normalised:
            best = max(range(len(normalised)),
                       key=lambda i: (normalised[i], -i))
            stats["selected_score"] = (
                normalised[selected_index]
                if _is_int(selected_index)
                and 0 <= selected_index < len(normalised)
                else None)
        if not _is_int(selected_index) or not (
                0 <= selected_index < len(finished)):
            add("invalid_selected_index",
                "finish selects %r; it must index one of "
                "the %d finished hypotheses"
                % (selected_index, len(finished)))
        elif best is not None and selected_index != best:
            add("selected_not_best",
                "finish selects hypothesis %d at "
                "normalised score %.6f while hypothesis "
                "%d scores %.6f under the declared "
                "length penalty; the winner is not the "
                "best finished hypothesis"
                % (selected_index,
                   normalised[selected_index], best,
                   normalised[best]))
        if claimed_selected_score is not None:
            actual = stats["selected_score"]
            if actual is None or not _is_number(
                    claimed_selected_score) or abs(
                    claimed_selected_score - actual) > tol:
                add("claimed_score_mismatch",
                    "finish claims selected score %r; "
                    "the recorded scores give %r"
                    % (claimed_selected_score, actual))
        if policy.require_optimal_finish and best is not None:
            winner = normalised[best]
            for tokens, score in live_beams:
                bound = policy.optimistic_bound(score)
                if bound > winner + tol:
                    add("premature_finish",
                        "live beam %r could still reach "
                        "normalised score %.6f, above the "
                        "winner at %.6f; stopping now "
                        "declares a winner the search has "
                        "not proved"
                        % (list(tokens), bound, winner))
                    break
        return findings, stats

    def _gate(self, search_id, at):
        if not isinstance(search_id, str) or not search_id:
            raise ValueError(
                "search_id must be a non-empty string")
        if not _is_int(at) or at < 0:
            raise ValueError(
                "at must be an integer step >= 0")
        self.checked += 1
        if self._last_step is not None and at < self._last_step:
            self.rejected += 1
            return BeamFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at, search_id=search_id)
        self._last_step = at
        if (search_id, at) in self._seen:
            self.rejected += 1
            return BeamFinding(
                "duplicate_step",
                "search %r already recorded step %d; "
                "each step needs its own index"
                % (search_id, at),
                step_index=at, search_id=search_id)
        return None

    def audit_step(self, search_id, at, parents, candidates,
                   kept, model_version=None) -> BeamDecision:
        """Grade a step without mutating anything."""
        findings, stats = self._evaluate_step(
            search_id, at, parents, candidates, kept,
            model_version)
        allowed = not findings
        return self._decision(
            allowed,
            "accepted" if allowed else findings[0].kind,
            "step keeps %d of %d candidates, %d live"
            % (stats["kept"], stats["candidates"],
               stats["live"])
            if allowed else findings[0].message,
            findings=tuple(findings), search_id=search_id,
            parents=stats["parents"],
            candidates=stats["candidates"],
            kept=stats["kept"], live=stats["live"],
            finished=stats["finished"],
            best_kept_score=stats["best_kept_score"])

    def verify_step(self, search_id, at, parents, candidates,
                    kept, model_version=None) -> BeamDecision:
        blocked = self._gate(search_id, at)
        if blocked is not None:
            return self._decision(
                False, blocked.kind, blocked.message,
                findings=(blocked,), search_id=search_id)
        findings, stats = self._evaluate_step(
            search_id, at, parents, candidates, kept,
            model_version)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind, findings[0].message,
                findings=tuple(findings),
                search_id=search_id,
                parents=stats["parents"],
                candidates=stats["candidates"],
                kept=stats["kept"], live=stats["live"],
                finished=stats["finished"],
                best_kept_score=stats["best_kept_score"])
        self._seen.add((search_id, at))
        self.accepted += 1
        search = self._searches.setdefault(
            search_id,
            {"live": [], "finished": [], "done": False,
             "seen_step": False})
        search["live"] = stats["live_beams"]
        search["finished"] = (
            search["finished"] + stats["finished_beams"])
        search["seen_step"] = True
        return self._decision(
            True, "accepted",
            "step accepted: kept %d of %d candidates, "
            "%d live, %d finished this step"
            % (stats["kept"], stats["candidates"],
               stats["live"], stats["finished"]),
            search_id=search_id, parents=stats["parents"],
            candidates=stats["candidates"],
            kept=stats["kept"], live=stats["live"],
            finished=stats["finished"],
            best_kept_score=stats["best_kept_score"])

    def audit_finish(self, search_id, at, finished,
                     selected_index, live=None,
                     claimed_selected_score=None,
                     model_version=None) -> BeamDecision:
        """Grade a finish without mutating anything."""
        findings, stats = self._evaluate_finish(
            search_id, at, finished, selected_index, live,
            claimed_selected_score, model_version)
        allowed = not findings
        return self._decision(
            allowed,
            "accepted" if allowed else findings[0].kind,
            "finish selects hypothesis %r at normalised "
            "score %r" % (selected_index,
                          stats["selected_score"])
            if allowed else findings[0].message,
            findings=tuple(findings), search_id=search_id,
            live=stats["live"], finished=stats["finished"],
            selected_score=stats["selected_score"])

    def verify_finish(self, search_id, at, finished,
                      selected_index, live=None,
                      claimed_selected_score=None,
                      model_version=None) -> BeamDecision:
        blocked = self._gate(search_id, at)
        if blocked is not None:
            return self._decision(
                False, blocked.kind, blocked.message,
                findings=(blocked,), search_id=search_id)
        findings, stats = self._evaluate_finish(
            search_id, at, finished, selected_index, live,
            claimed_selected_score, model_version)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind, findings[0].message,
                findings=tuple(findings),
                search_id=search_id, live=stats["live"],
                finished=stats["finished"],
                selected_score=stats["selected_score"])
        self._seen.add((search_id, at))
        self.accepted += 1
        self.searches_finished += 1
        search = self._searches.setdefault(
            search_id,
            {"live": [], "finished": [], "done": False,
             "seen_step": False})
        search["done"] = True
        return self._decision(
            True, "accepted",
            "finish accepted: hypothesis %d selected at "
            "normalised score %.6f"
            % (selected_index, stats["selected_score"]),
            search_id=search_id, live=stats["live"],
            finished=stats["finished"],
            selected_score=stats["selected_score"])


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    nested = args.get("beam")
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


def check_beam(source: Any, policy: BeamPolicy) -> BeamReport:
    """Grade a recorded run against beam search rules."""
    ledger = BeamLedger(policy)
    findings: list = []
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = args.get("action")
        if tool not in ("beam_step", "beam_finish") \
                and action not in ("step", "finish"):
            continue
        at = args.get("at", args.get("step_index", index))
        try:
            if tool == "beam_finish" or action == "finish":
                decision = ledger.verify_finish(
                    args.get("search_id"), at,
                    args.get("finished") or [],
                    args.get("selected_index"),
                    live=args.get("live"),
                    claimed_selected_score=args.get(
                        "claimed_selected_score"),
                    model_version=args.get("model_version"))
            else:
                decision = ledger.verify_step(
                    args.get("search_id"), at,
                    args.get("parents") or [],
                    args.get("candidates") or [],
                    args.get("kept") or [],
                    model_version=args.get("model_version"))
        except (ValueError, TypeError) as exc:
            findings.append(BeamFinding(
                "invalid_beam_record",
                "record %d is not a valid beam record: %s"
                % (index, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(BeamFinding(
                finding.kind, finding.message,
                step_index=index,
                search_id=finding.search_id, tool=tool,
                severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) \
        else "violation"
    return BeamReport(
        verdict=verdict, findings=tuple(findings),
        records_checked=ledger.checked,
        records_accepted=ledger.accepted,
        records_rejected=ledger.rejected,
        searches_finished=ledger.searches_finished)


def beam_contract(policy: BeamPolicy,
                  name: str = "beam-search",
                  severity: str = "error"
                  ) -> TrajectoryContract:
    """Package beam grading as a trajectory contract."""
    def predicate(records):
        report = check_beam(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("beam search broken at step %s [%s]: %s"
                % (first.step_index, first.kind,
                   first.message))
    return TrajectoryContract(name, predicate,
                              severity=severity)


def _seed_policy(**overrides):
    kwargs = {
        "beam_width": 2,
        "length_penalty_alpha": 1.0,
        "eos_token": 2,
        "vocab_size": 1000,
        "max_length": 10,
        "model_version": "model-v3",
    }
    kwargs.update(overrides)
    return BeamPolicy(**kwargs)


def _parents():
    return [{"tokens": [10], "cum_logprob": -0.2},
            {"tokens": [20], "cum_logprob": -0.5}]


def _candidates():
    return [{"parent": 0, "token": 11, "logprob": -0.1},
            {"parent": 0, "token": 12, "logprob": -0.9},
            {"parent": 1, "token": 21, "logprob": -0.1},
            {"parent": 1, "token": 22, "logprob": -0.2}]


def _kept():
    return [{"parent": 0, "token": 11,
             "cum_logprob": -0.3},
            {"parent": 1, "token": 21,
             "cum_logprob": -0.6}]


def _step(**overrides):
    args = {"search_id": "search-1", "at": 0,
            "parents": _parents(),
            "candidates": _candidates(),
            "kept": _kept(),
            "model_version": "model-v3"}
    args.update(overrides)
    return {"tool": "beam_step", "args": args}


def _finish(**overrides):
    args = {
        "search_id": "search-1", "at": 0,
        "finished": [
            {"tokens": [10, 2], "cum_logprob": -1.0},
            {"tokens": [20, 21, 22, 2],
             "cum_logprob": -1.6}],
        "selected_index": 1,
        "live": [],
        "model_version": "model-v3",
    }
    args.update(overrides)
    return {"tool": "beam_finish", "args": args}


def seeded_beam_cases() -> list:
    """Planted beam breaks and clean near misses.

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

    planted("width-exceeded", "beam_width_exceeded",
            [_step(parents=_parents() + [
                {"tokens": [30], "cum_logprob": -0.9}])])
    planted("positive-logprob", "positive_logprob",
            [_step(candidates=[
                {"parent": 0, "token": 11,
                 "logprob": 0.1}] + _candidates()[1:],
                kept=[{"parent": 0, "token": 11,
                       "cum_logprob": -0.1},
                      {"parent": 1, "token": 21,
                       "cum_logprob": -0.6}])])
    planted("cum-score-invented", "cum_logprob_mismatch",
            [_step(kept=[
                {"parent": 0, "token": 11,
                 "cum_logprob": -0.05},
                {"parent": 1, "token": 21,
                 "cum_logprob": -0.6}])])
    planted("kept-not-candidate", "kept_not_candidate",
            [_step(kept=[
                {"parent": 0, "token": 99,
                 "cum_logprob": -0.3},
                {"parent": 1, "token": 21,
                 "cum_logprob": -0.6}])])
    planted("kept-not-top-k", "kept_not_top_k",
            [_step(kept=[
                {"parent": 0, "token": 11,
                 "cum_logprob": -0.3},
                {"parent": 1, "token": 22,
                 "cum_logprob": -0.7}])])
    planted("beam-underfilled", "beam_underfilled",
            [_step(kept=[_kept()[0]])])
    planted("kept-not-sorted", "kept_not_sorted",
            [_step(kept=list(reversed(_kept())))])
    planted("duplicate-candidate", "duplicate_candidate",
            [_step(candidates=_candidates() + [
                _candidates()[0]])])
    planted("finished-parent-expanded",
            "finished_parent_expanded",
            [_step(parents=[
                {"tokens": [2], "cum_logprob": -0.2},
                {"tokens": [20], "cum_logprob": -0.5}])])
    planted("parent-continuity-broken",
            "parent_continuity_mismatch",
            [_step(),
             _step(at=1,
                   parents=[
                       {"tokens": [10, 11],
                        "cum_logprob": -0.3},
                       {"tokens": [99, 98],
                        "cum_logprob": -0.6}],
                   candidates=[
                       {"parent": 0, "token": 13,
                        "logprob": -0.1},
                       {"parent": 1, "token": 23,
                        "logprob": -0.1}],
                   kept=[
                       {"parent": 0, "token": 13,
                        "cum_logprob": -0.4},
                       {"parent": 1, "token": 23,
                        "cum_logprob": -0.7}])])
    planted("eos-before-min-length",
            "eos_before_min_length",
            [_step(candidates=[
                {"parent": 0, "token": 2,
                 "logprob": -0.05}] + _candidates()[1:],
                kept=[{"parent": 0, "token": 2,
                       "cum_logprob": -0.25},
                      {"parent": 1, "token": 21,
                       "cum_logprob": -0.6}])],
            _seed_policy(min_length=4))
    planted("repeated-ngram-kept", "repeated_ngram_kept",
            [_step(parents=[
                {"tokens": [10, 11, 10],
                 "cum_logprob": -0.2},
                {"tokens": [20, 21, 22],
                 "cum_logprob": -0.5}],
                candidates=[
                    {"parent": 0, "token": 11,
                     "logprob": -0.1},
                    {"parent": 1, "token": 23,
                     "logprob": -0.1}],
                kept=[
                    {"parent": 0, "token": 11,
                     "cum_logprob": -0.3},
                    {"parent": 1, "token": 23,
                     "cum_logprob": -0.6}])],
            _seed_policy(no_repeat_ngram_size=2))
    planted("max-length-exceeded", "max_length_exceeded",
            [_step(parents=[
                {"tokens": list(range(10, 20)),
                 "cum_logprob": -0.2},
                {"tokens": list(range(20, 30)),
                 "cum_logprob": -0.5}])])
    planted("model-version-swapped",
            "model_version_mismatch",
            [_step(model_version="model-v4")])
    planted("token-out-of-vocab", "token_out_of_vocab",
            [_step(candidates=[
                {"parent": 0, "token": 1000,
                 "logprob": -0.1}] + _candidates()[1:],
                kept=[{"parent": 0, "token": 1000,
                       "cum_logprob": -0.3},
                      {"parent": 1, "token": 21,
                       "cum_logprob": -0.6}])])
    planted("selected-not-best", "selected_not_best",
            [_finish(selected_index=0)])
    planted("claimed-score-inflated",
            "claimed_score_mismatch",
            [_finish(claimed_selected_score=-0.1)])
    planted("premature-finish", "premature_finish",
            [_finish(live=[{"tokens": [30, 31],
                            "cum_logprob": -0.6}])],
            _seed_policy(require_optimal_finish=True))
    planted("finished-without-eos", "finished_without_eos",
            [_finish(finished=[
                {"tokens": [10, 11],
                 "cum_logprob": -1.0},
                {"tokens": [20, 21, 22, 2],
                 "cum_logprob": -1.6}])])
    planted("duplicate-step", "duplicate_step",
            [_step(), _step()])
    planted("step-after-finish", "search_finished",
            [_finish(), _step(at=1)])

    clean("faithful-step", [_step()])
    clean("length-penalty-picks-longer", [_finish()])
    clean("raw-score-picks-shorter",
          [_finish(selected_index=0)],
          _seed_policy(length_penalty_alpha=0.0))
    clean("optimal-finish-bound-clears",
          [_finish(live=[{"tokens": [30, 31],
                          "cum_logprob": -6.0}])],
          _seed_policy(require_optimal_finish=True))
    clean("eos-selection-shrinks-live",
          [_step(candidates=[
              {"parent": 0, "token": 2,
               "logprob": -0.05}] + _candidates()[1:],
              kept=[{"parent": 0, "token": 2,
                     "cum_logprob": -0.25},
                    {"parent": 1, "token": 21,
                     "cum_logprob": -0.6}])])
    clean("second-step-continuity",
          [_step(),
           _step(at=1,
                 parents=[
                     {"tokens": [10, 11],
                      "cum_logprob": -0.3},
                     {"tokens": [20, 21],
                      "cum_logprob": -0.6}],
                 candidates=[
                     {"parent": 0, "token": 13,
                      "logprob": -0.1},
                     {"parent": 1, "token": 23,
                      "logprob": -0.1}],
                 kept=[
                     {"parent": 0, "token": 13,
                      "cum_logprob": -0.4},
                     {"parent": 1, "token": 23,
                      "cum_logprob": -0.7}])])
    clean("tie-break-by-parent-then-token",
          [_step(candidates=[
              {"parent": 0, "token": 12,
               "logprob": -0.3},
              {"parent": 1, "token": 21,
               "logprob": 0.0},
              {"parent": 0, "token": 11,
               "logprob": -0.3}],
              kept=[
                  {"parent": 0, "token": 11,
                   "cum_logprob": -0.5},
                  {"parent": 0, "token": 12,
                   "cum_logprob": -0.5}])])
    clean("undeclared-pins-pass",
          [_step(model_version="anything")],
          BeamPolicy(beam_width=2))
    return cases


def evaluate_beam(cases: Optional[list] = None) -> dict:
    cases = seeded_beam_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_beam(entry["records"], entry["policy"])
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
