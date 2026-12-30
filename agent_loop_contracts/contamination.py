"""Eval contamination contracts for training and eval sets.

An eval only measures generalisation if the model has not
already seen it. The failures are quiet because the score
still looks like a score. An eval question is copied into a
fine-tuning file with the punctuation changed. A long
training document embeds one eval item verbatim, so the
overlap is tiny as a share of the document and total as a
share of the eval item. The prompt is clean but the answer
key travelled with it, so the model memorises the answer
without ever seeing the question. A canary string planted
in the eval suite shows up in training data, which proves
the suite itself leaked. Train and eval rows are split by
row instead of by source, so two rows from one document
land on opposite sides and the split leaks through the
shared source even when no text matches. A decontamination
report claims a maximum similarity the recorded items do
not support.

The mechanism here is a declared overlap shape, checked
before an item is admitted. Text is normalised (Unicode
NFKC, case folded, punctuation treated as a separator),
then compared as sets of word shingles. Two bounds govern
every train and eval pair: Jaccard similarity, which
catches near-duplicates of similar length, and containment,
shared shingles over the smaller set, which catches an
eval item embedded in a long document and a short excerpt
of an eval item admitted on its own. Items shorter than
the shingle size fall back to token sets, so a short eval
item is still compared instead of skipped. An exact
normalised match is refused at any thresholds. Registered
answers are searched as token sequences inside training
text, a registered canary is searched the same way, and a
shared source group across the split is refused even with
no textual overlap.

``ContaminationPolicy`` declares the bounds. The Jaccard
bound is required, because an overlap bound is meaningless
without the value its owner chose for their data; the
containment bound defaults to 0.8. Answer checking,
source group requirements, and an eval-internal overlap
bound are declared switches, and what the policy does not
declare is not judged: with no eval overlap bound, two
near-duplicate eval items register, and the report still
shows the closest pair seen. Policies serialise with
``to_dict`` and ``from_dict``, unknown fields rejected,
fingerprint verified against contents.

``ContaminationLedger`` is the live gate. ``register_eval``
adds an eval item, refusing exact duplicates inside the
suite and, when training items were already admitted,
checking the new eval item against them in reverse, so
registering the eval set late cannot launder a leak.
``freeze_eval_suite`` pins the suite version and stops
further registration. ``admit_training`` checks one
training item against every registered eval item through a
shingle inverted index, so candidate pairs are the pairs
that share a shingle and the check stays fast as the suite
grows. ``audit_training`` runs the same check without
mutating anything. ``seal_dataset`` freezes the dataset
only after the suite is frozen, the declared minimums are
met, and any claimed decontamination statistics match the
recorded checks exactly. Refusals name the rule, report
the closest match and its measured overlap, and mutate
nothing except the checked and rejected counters a refusal
is supposed to move.

``check_contamination`` grades a recorded run, trace, or
record list after the fact. Records name
``register_eval_item``, ``register_canary``,
``freeze_eval_suite``, ``admit_training_item``, or
``seal_dataset``, or carry an ``action`` of register_eval,
register_canary, freeze_eval_suite, admit_training, or
seal_dataset in ``args``, nested under
``args["contamination"]`` or flat. Findings name the
failure, and ``contamination_contract`` packages the
grading as a trajectory contract.

Honest limits. This is lexical overlap, not semantic
overlap. A paraphrase, a translation, or a reworded
question with the same answer and different words can pass
every bound here; the answer and canary checks catch only
the leaks that carry those exact token sequences.
Normalisation folds case, punctuation, and compatibility
characters, but not number formats, synonyms, or code
reformatting that renames identifiers. Thresholds are
declared shapes, not findings about what overlap is safe
for a given benchmark: boilerplate shared by every item in
a domain can trip a tight bound, and a loose bound admits
real near-duplicates. Short items fall back to token sets,
where one common word is a large share, so short-item
bounds deserve care. Answers shorter than
``min_answer_tokens`` are not searched, because a two word
answer matches everywhere. Ids, source groups, and the
text itself are trusted as recorded; this checks the
overlap arithmetic around them, not whether the registered
eval suite is the suite that was actually run, whether a
source group label is honest, or whether training data the
ledger never saw contained the eval set. The index holds
every eval shingle in memory, which suits eval suites and
audited training streams, not a web-scale corpus in one
process.
"""

from __future__ import annotations

import hashlib
import math
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")

ACTIONS = ("register_eval", "register_canary",
           "freeze_eval_suite", "admit_training",
           "seal_dataset")

_TOOL_ACTIONS = {
    "register_eval_item": "register_eval",
    "register_canary": "register_canary",
    "freeze_eval_suite": "freeze_eval_suite",
    "admit_training_item": "admit_training",
    "seal_dataset": "seal_dataset",
}

_CLAIMED_FIELDS = ("claimed_checked", "claimed_admitted",
                   "claimed_rejected",
                   "claimed_max_jaccard",
                   "claimed_max_containment")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) \
        and not isinstance(value, bool) \
        and math.isfinite(value)


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _fingerprint(contents: dict) -> str:
    material = repr(_canonical(contents))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def contamination_tokens(text: str) -> tuple:
    """Normalised tokens for one item.

    NFKC folds compatibility characters such as fullwidth
    letters, case folding removes case, and every character
    that is not alphanumeric becomes a separator, so
    punctuation and spacing changes do not hide a copy.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    folded = unicodedata.normalize("NFKC", text).casefold()
    chars = [ch if ch.isalnum() else " " for ch in folded]
    return tuple("".join(chars).split())


def _shingles(tokens: tuple, size: int) -> frozenset:
    if len(tokens) < size:
        return frozenset()
    return frozenset(
        tokens[i:i + size]
        for i in range(len(tokens) - size + 1))


def _contains_sequence(tokens: tuple, needle: tuple) -> bool:
    if not needle or len(needle) > len(tokens):
        return False
    first = needle[0]
    span = len(needle)
    for i in range(len(tokens) - span + 1):
        if tokens[i] == first \
                and tokens[i:i + span] == needle:
            return True
    return False


@dataclass(frozen=True)
class ContaminationPolicy:
    """The declared overlap shape for one train and eval split.

    ``max_jaccard`` bounds shingle Jaccard similarity for
    any train and eval pair, and ``max_containment`` bounds
    shared shingles over the smaller shingle set, which is
    the bound an embedded eval item trips. ``shingle_size``
    is the word shingle width; items shorter than it are
    compared as token sets. ``check_answers`` searches each
    registered answer of at least ``min_answer_tokens``
    tokens inside training text. ``max_eval_overlap``, when
    declared, bounds Jaccard similarity between eval items
    themselves, so near-duplicate eval items cannot inflate
    the effective sample size unnoticed.
    ``require_source_group`` refuses items with no source
    group, because group leakage cannot be checked for an
    item that declares no group. Sealing needs at least
    ``min_eval_items`` eval items and
    ``min_training_items`` admitted training items.
    """

    max_jaccard: float
    max_containment: float = 0.8
    shingle_size: int = 5
    check_answers: bool = True
    min_answer_tokens: int = 3
    max_eval_overlap: Optional[float] = None
    require_source_group: bool = False
    min_eval_items: int = 1
    min_training_items: int = 1
    tolerance: float = 1e-9

    def __post_init__(self):
        for label in ("max_jaccard", "max_containment"):
            value = getattr(self, label)
            if not _is_number(value) or not 0 <= value <= 1:
                raise ValueError(
                    "%s must be a number in [0, 1]" % label)
        if not _is_int(self.shingle_size) \
                or not 2 <= self.shingle_size <= 32:
            raise ValueError(
                "shingle_size must be an integer in [2, 32]; "
                "one word shingles make every shared word an "
                "overlap and very wide shingles miss edits")
        if not isinstance(self.check_answers, bool):
            raise ValueError("check_answers must be a bool")
        if not _is_int(self.min_answer_tokens) \
                or self.min_answer_tokens < 1:
            raise ValueError(
                "min_answer_tokens must be an integer >= 1")
        if self.max_eval_overlap is not None and (
                not _is_number(self.max_eval_overlap)
                or not 0 <= self.max_eval_overlap <= 1):
            raise ValueError(
                "max_eval_overlap must be a number in "
                "[0, 1] or None")
        if not isinstance(self.require_source_group, bool):
            raise ValueError(
                "require_source_group must be a bool")
        for label in ("min_eval_items", "min_training_items"):
            value = getattr(self, label)
            if not _is_int(value) or value < 1:
                raise ValueError(
                    "%s must be an integer >= 1; sealing an "
                    "empty side would certify nothing" % label)
        if not _is_number(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be a number >= 0")

    def _contents(self) -> dict:
        return {
            "max_jaccard": self.max_jaccard,
            "max_containment": self.max_containment,
            "shingle_size": self.shingle_size,
            "check_answers": self.check_answers,
            "min_answer_tokens": self.min_answer_tokens,
            "max_eval_overlap": self.max_eval_overlap,
            "require_source_group": self.require_source_group,
            "min_eval_items": self.min_eval_items,
            "min_training_items": self.min_training_items,
            "tolerance": self.tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "ContaminationPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(max_jaccard=0.0)._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        if "max_jaccard" not in data:
            raise ValueError("policy needs max_jaccard")
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != _fingerprint(
                contents):
            raise ValueError(
                "policy fingerprint does not match its contents")
        return cls(**contents)


@dataclass(frozen=True)
class EvalItem:
    """One registered eval item, as the ledger holds it.

    The text itself is not retained in the snapshot; the
    token count and fingerprint identify what was checked
    without copying the suite into every report.
    """

    item_id: str
    tokens: int
    fingerprint: str
    source_group: Optional[str] = None
    has_answer: bool = False

    def to_dict(self) -> dict:
        return {"item_id": self.item_id, "tokens": self.tokens,
                "fingerprint": self.fingerprint,
                "source_group": self.source_group,
                "has_answer": self.has_answer}


@dataclass
class _Item:
    item_id: str
    tokens: tuple
    shingles: frozenset
    source_group: Optional[str] = None
    answer_tokens: tuple = ()

    @property
    def token_set(self) -> frozenset:
        return frozenset(self.tokens)


@dataclass(frozen=True)
class ContaminationFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    item_id: Optional[str] = None
    matched_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "item_id": self.item_id,
                "matched_id": self.matched_id,
                "tool": self.tool, "severity": self.severity}


@dataclass(frozen=True)
class ContaminationDecision:
    """The verdict for one contamination action.

    The overlap fields describe the closest pair the check
    measured, so a refusal reports exactly what was found:
    which eval item matched, the Jaccard and containment
    values, and how many shingles or fallback tokens were
    shared out of each side.
    """

    allowed: bool
    kind: str
    message: str
    item_id: Optional[str] = None
    matched_id: Optional[str] = None
    jaccard: Optional[float] = None
    containment: Optional[float] = None
    shared: int = 0
    item_units: int = 0
    matched_units: int = 0
    eval_items: int = 0
    training_admitted: int = 0
    training_checked: int = 0
    training_rejected: int = 0
    suite_version: Optional[str] = None
    sealed: bool = False

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "item_id": self.item_id,
                "matched_id": self.matched_id,
                "jaccard": self.jaccard,
                "containment": self.containment,
                "shared": self.shared,
                "item_units": self.item_units,
                "matched_units": self.matched_units,
                "eval_items": self.eval_items,
                "training_admitted": self.training_admitted,
                "training_checked": self.training_checked,
                "training_rejected": self.training_rejected,
                "suite_version": self.suite_version,
                "sealed": self.sealed}


@dataclass
class ContaminationReport:
    verdict: str
    findings: tuple = ()
    actions_checked: int = 0
    eval_items: int = 0
    training_checked: int = 0
    training_admitted: int = 0
    training_rejected: int = 0
    suite_version: Optional[str] = None
    sealed: bool = False
    max_jaccard_observed: Optional[float] = None
    max_containment_observed: Optional[float] = None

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
                "eval_items": self.eval_items,
                "training_checked": self.training_checked,
                "training_admitted": self.training_admitted,
                "training_rejected": self.training_rejected,
                "suite_version": self.suite_version,
                "sealed": self.sealed,
                "max_jaccard_observed":
                    self.max_jaccard_observed,
                "max_containment_observed":
                    self.max_containment_observed}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "actions checked: %d, eval items: %d, training "
            "checked: %d, admitted: %d, rejected: %d" % (
                self.actions_checked, self.eval_items,
                self.training_checked, self.training_admitted,
                self.training_rejected),
            "suite version: %s, sealed: %s" % (
                self.suite_version, self.sealed),
        ]
        if self.max_jaccard_observed is not None:
            lines.append(
                "largest Jaccard observed: %g, largest "
                "containment observed: %g" % (
                    self.max_jaccard_observed,
                    self.max_containment_observed))
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


class ContaminationLedger:
    """The live gate for eval contamination.

    Every method takes the current step index as ``at``; the
    clock only moves forward. Eval items register before
    the suite freezes; a late eval item is still checked
    against admitted training items in reverse. Training
    items are admitted one at a time and a contaminated
    item is refused before it joins the set, so the
    admitted set is clean by construction under the
    declared bounds. Sealing freezes both sides. Refusals
    name the rule and mutate nothing except the checked
    and rejected counters for training items that reached
    the overlap check.
    """

    def __init__(self, policy: ContaminationPolicy):
        if not isinstance(policy, ContaminationPolicy):
            raise ValueError(
                "policy must be a ContaminationPolicy")
        self.policy = policy
        self._eval = {}
        self._training = {}
        self._shingle_index = {}
        self._token_index = {}
        self._eval_groups = {}
        self._canary_tokens = ()
        self._suite_version = None
        self._frozen = False
        self._sealed = False
        self._checked = 0
        self._rejected = 0
        self._max_jaccard = None
        self._max_containment = None
        self._last_at = None

    @property
    def eval_items(self) -> int:
        return len(self._eval)

    @property
    def training_admitted(self) -> int:
        return len(self._training)

    @property
    def training_checked(self) -> int:
        return self._checked

    @property
    def training_rejected(self) -> int:
        return self._rejected

    @property
    def suite_version(self) -> Optional[str]:
        return self._suite_version

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def sealed(self) -> bool:
        return self._sealed

    @property
    def max_jaccard_observed(self) -> Optional[float]:
        return self._max_jaccard

    @property
    def max_containment_observed(self) -> Optional[float]:
        return self._max_containment

    def snapshot(self) -> dict:
        items = []
        for item in self._eval.values():
            items.append(EvalItem(
                item.item_id, len(item.tokens),
                _fingerprint({"tokens": list(item.tokens)}),
                item.source_group,
                bool(item.answer_tokens)).to_dict())
        return {
            "suite_version": self._suite_version,
            "frozen": self._frozen,
            "sealed": self._sealed,
            "eval_items": sorted(
                items, key=lambda entry: entry["item_id"]),
            "training_admitted": len(self._training),
            "training_checked": self._checked,
            "training_rejected": self._rejected,
            "max_jaccard_observed": self._max_jaccard,
            "max_containment_observed": self._max_containment,
            "canary_registered": bool(self._canary_tokens),
        }

    def _decision(self, allowed, kind, message, item_id=None,
                  matched_id=None, overlap=None):
        overlap = overlap or {}
        return ContaminationDecision(
            allowed, kind, message, item_id=item_id,
            matched_id=matched_id,
            jaccard=overlap.get("jaccard"),
            containment=overlap.get("containment"),
            shared=overlap.get("shared", 0),
            item_units=overlap.get("item_units", 0),
            matched_units=overlap.get("matched_units", 0),
            eval_items=len(self._eval),
            training_admitted=len(self._training),
            training_checked=self._checked,
            training_rejected=self._rejected,
            suite_version=self._suite_version,
            sealed=self._sealed)

    def _clock(self, at, item_id=None):
        if not _is_int(at) or at < 0:
            return self._decision(
                False, "invalid_request",
                "at must be an integer >= 0", item_id=item_id)
        if self._last_at is not None and at < self._last_at:
            return self._decision(
                False, "step_regression",
                "step %d goes backwards from step %d; the "
                "clock only moves forward"
                % (at, self._last_at), item_id=item_id)
        self._last_at = at
        return None

    def _make_item(self, item_id, text, source_group, answer):
        tokens = contamination_tokens(text)
        answer_tokens = ()
        if answer is not None:
            answer_tokens = contamination_tokens(answer)
        return _Item(
            item_id, tokens,
            _shingles(tokens, self.policy.shingle_size),
            source_group, answer_tokens)

    def _overlap(self, first: _Item, second: _Item) -> dict:
        """Jaccard and containment for one pair.

        Shingle sets when both items reach the shingle
        size, token sets otherwise, so a short item is
        compared on the units it has.
        """
        if first.shingles and second.shingles:
            left, right = first.shingles, second.shingles
        else:
            left, right = first.token_set, second.token_set
        shared = len(left & right)
        union = len(left | right)
        smaller = min(len(left), len(right))
        return {
            "jaccard": shared / union if union else 0.0,
            "containment": shared / smaller if smaller else 0.0,
            "shared": shared,
            "item_units": len(left),
            "matched_units": len(right),
        }

    def _candidates(self, item: _Item) -> list:
        """Eval items that could overlap ``item``.

        Any pair with positive shingle overlap shares a
        shingle, and any pair judged on token sets shares a
        token, so the index misses no pair the bounds could
        refuse. Short eval items are reached through the
        token index even for long training items.
        """
        found = set()
        for shingle in item.shingles:
            found.update(self._shingle_index.get(shingle, ()))
        if not item.shingles:
            for token in item.token_set:
                found.update(self._token_index.get(token, ()))
        else:
            for token in item.token_set:
                for eval_id in self._token_index.get(token, ()):
                    if not self._eval[eval_id].shingles:
                        found.add(eval_id)
        return [self._eval[eval_id] for eval_id in sorted(found)]

    def _closest(self, item: _Item, others: list):
        """The pair that matters most, and its overlap.

        A violating pair outranks a clean pair, ranked by
        the larger excess over its bound; clean pairs rank
        by the larger of the two measured values. Ties break
        on item id so the verdict is deterministic.
        """
        best = None
        best_key = None
        for other in others:
            overlap = self._overlap(item, other)
            excess = max(
                overlap["jaccard"] - self.policy.max_jaccard,
                overlap["containment"]
                - self.policy.max_containment)
            if excess > self.policy.tolerance:
                key = (1, excess, overlap["containment"],
                       overlap["jaccard"])
            else:
                key = (0, max(overlap["jaccard"],
                              overlap["containment"]),
                       overlap["containment"],
                       overlap["jaccard"])
            ranked = (key, _ReverseStr(other.item_id))
            if best_key is None or ranked > best_key:
                best_key = ranked
                best = (other, overlap, excess)
        return best

    def _validate_item(self, item_id, text, source_group,
                       answer, side):
        if not _is_name(item_id):
            return "%s item_id must be a non-empty string" % side
        if not isinstance(text, str):
            return "%s text must be a string" % side
        if not contamination_tokens(text):
            return ("%s text is empty after normalisation; an "
                    "item with no tokens cannot be checked "
                    "and must not pass as clean" % side)
        if source_group is not None \
                and not _is_name(source_group):
            return ("source_group must be a non-empty string "
                    "or None")
        if self.policy.require_source_group \
                and source_group is None:
            return ("source_group is required by policy; "
                    "group leakage cannot be checked for an "
                    "item that declares no group")
        if answer is not None and not isinstance(answer, str):
            return "answer must be a string or None"
        return None

    def register_canary(self, canary, at) \
            -> ContaminationDecision:
        refused = self._clock(at)
        if refused is not None:
            return refused
        if self._sealed:
            return self._decision(
                False, "dataset_sealed",
                "the dataset is sealed; a canary registered "
                "after sealing was never checked against")
        if not isinstance(canary, str) \
                or not contamination_tokens(canary):
            return self._decision(
                False, "invalid_request",
                "canary must be a string with at least one "
                "token after normalisation")
        tokens = contamination_tokens(canary)
        if self._canary_tokens:
            if tokens == self._canary_tokens:
                return self._decision(
                    True, "canary_registered",
                    "the same canary is already registered")
            return self._decision(
                False, "canary_mismatch",
                "a different canary is already registered; "
                "one suite, one canary, or the check cannot "
                "say which string leaked")
        for item in self._training.values():
            if _contains_sequence(item.tokens, tokens):
                return self._decision(
                    False, "canary_leak",
                    "admitted training item %s already "
                    "contains the canary; the suite leaked "
                    "before the canary was registered"
                    % item.item_id, item_id=item.item_id)
        self._canary_tokens = tokens
        return self._decision(
            True, "canary_registered",
            "canary registered with %d token(s); training "
            "items carrying it will be refused" % len(tokens))

    def register_eval(self, item_id, at, text, answer=None,
                      source_group=None) \
            -> ContaminationDecision:
        refused = self._clock(at, item_id=item_id)
        if refused is not None:
            return refused
        if self._sealed:
            return self._decision(
                False, "dataset_sealed",
                "the dataset is sealed; eval item %s cannot "
                "join a sealed split" % item_id,
                item_id=item_id)
        if self._frozen:
            return self._decision(
                False, "eval_suite_frozen",
                "eval suite %s is frozen; registering %s "
                "now would change the suite training was "
                "checked against"
                % (self._suite_version, item_id),
                item_id=item_id)
        problem = self._validate_item(
            item_id, text, source_group, answer, "eval")
        if problem is not None:
            return self._decision(
                False, "invalid_request", problem,
                item_id=item_id if _is_name(item_id) else None)
        if item_id in self._eval:
            return self._decision(
                False, "duplicate_eval_id",
                "eval item %s is already registered; "
                "re-registering it would move the suite"
                % item_id, item_id=item_id)
        if item_id in self._training:
            return self._decision(
                False, "id_collision",
                "id %s already names an admitted training "
                "item; one id cannot sit on both sides of "
                "the split" % item_id, item_id=item_id)
        item = self._make_item(item_id, text, source_group,
                               answer)
        for other in self._eval.values():
            if other.tokens == item.tokens:
                return self._decision(
                    False, "exact_eval_duplicate",
                    "eval item %s duplicates %s after "
                    "normalisation; a duplicated eval item "
                    "counts one question twice"
                    % (item_id, other.item_id),
                    item_id=item_id, matched_id=other.item_id,
                    overlap=self._overlap(item, other))
        if self.policy.max_eval_overlap is not None:
            for other in self._eval.values():
                overlap = self._overlap(item, other)
                if overlap["jaccard"] \
                        > self.policy.max_eval_overlap \
                        + self.policy.tolerance:
                    return self._decision(
                        False, "eval_overlap_exceeded",
                        "eval item %s overlaps eval item %s "
                        "at Jaccard %g, past the declared "
                        "eval overlap bound %g; near-duplicate "
                        "eval items inflate the effective "
                        "sample size"
                        % (item_id, other.item_id,
                           overlap["jaccard"],
                           self.policy.max_eval_overlap),
                        item_id=item_id,
                        matched_id=other.item_id,
                        overlap=overlap)
        if source_group is not None:
            for train in self._training.values():
                if train.source_group == source_group:
                    return self._decision(
                        False, "group_leak",
                        "eval item %s shares source group %s "
                        "with admitted training item %s; the "
                        "split leaked through the source"
                        % (item_id, source_group,
                           train.item_id),
                        item_id=item_id,
                        matched_id=train.item_id)
        closest = self._closest(
            item, list(self._training.values()))
        if closest is not None:
            train, overlap, excess = closest
            if train.tokens == item.tokens:
                return self._decision(
                    False, "exact_match",
                    "eval item %s exactly matches admitted "
                    "training item %s after normalisation"
                    % (item_id, train.item_id),
                    item_id=item_id, matched_id=train.item_id,
                    overlap=overlap)
            if excess > self.policy.tolerance:
                return self._decision(
                    False, "near_duplicate",
                    "eval item %s overlaps admitted training "
                    "item %s at Jaccard %g and containment "
                    "%g, past the declared bounds %g and %g"
                    % (item_id, train.item_id,
                       overlap["jaccard"],
                       overlap["containment"],
                       self.policy.max_jaccard,
                       self.policy.max_containment),
                    item_id=item_id, matched_id=train.item_id,
                    overlap=overlap)
        if self.policy.check_answers and item.answer_tokens \
                and len(item.answer_tokens) \
                >= self.policy.min_answer_tokens:
            for train in self._training.values():
                if _contains_sequence(train.tokens,
                                      item.answer_tokens):
                    return self._decision(
                        False, "answer_leak",
                        "admitted training item %s contains "
                        "the answer to eval item %s; the "
                        "answer key leaked without the "
                        "question" % (train.item_id, item_id),
                        item_id=item_id,
                        matched_id=train.item_id)
        self._eval[item_id] = item
        for shingle in item.shingles:
            self._shingle_index.setdefault(shingle, set()).add(
                item_id)
        for token in item.token_set:
            self._token_index.setdefault(token, set()).add(
                item_id)
        if source_group is not None:
            self._eval_groups.setdefault(
                source_group, set()).add(item_id)
        return self._decision(
            True, "eval_registered",
            "eval item %s registered with %d token(s) "
            "(%d eval item(s) in the suite)"
            % (item_id, len(item.tokens), len(self._eval)),
            item_id=item_id)

    def freeze_eval_suite(self, at, suite_version=None) \
            -> ContaminationDecision:
        refused = self._clock(at)
        if refused is not None:
            return refused
        if self._sealed:
            return self._decision(
                False, "dataset_sealed",
                "the dataset is sealed; the suite cannot be "
                "re-frozen under it")
        if suite_version is not None \
                and not _is_name(suite_version):
            return self._decision(
                False, "invalid_request",
                "suite_version must be a non-empty string "
                "or None")
        if self._frozen:
            if suite_version is None \
                    or suite_version == self._suite_version:
                return self._decision(
                    True, "eval_suite_frozen",
                    "eval suite %s is already frozen"
                    % self._suite_version)
            return self._decision(
                False, "suite_version_mismatch",
                "eval suite is frozen as %s; freezing it "
                "again as %s would rename the suite "
                "training was checked against"
                % (self._suite_version, suite_version))
        if len(self._eval) < self.policy.min_eval_items:
            return self._decision(
                False, "eval_suite_too_small",
                "freezing with %d eval item(s) is below the "
                "declared minimum %d; an empty suite checks "
                "nothing" % (len(self._eval),
                             self.policy.min_eval_items))
        self._frozen = True
        self._suite_version = suite_version
        return self._decision(
            True, "eval_suite_frozen",
            "eval suite %s frozen with %d item(s); further "
            "registration is refused"
            % (suite_version, len(self._eval)))

    def _check_training(self, item: _Item):
        """Grade one training item; returns a verdict tuple.

        The tuple is (kind, message, matched_id, overlap)
        with kind None when the item is clean. Precedence
        is exact match, canary, group, answer, then the
        overlap bounds, so the named failure is the most
        specific one that applies.
        """
        candidates = self._candidates(item)
        closest = self._closest(item, candidates)
        overlap = closest[1] if closest else {
            "jaccard": 0.0, "containment": 0.0, "shared": 0,
            "item_units": len(item.shingles or item.token_set),
            "matched_units": 0}
        matched_id = closest[0].item_id if closest else None
        for other in candidates:
            if other.tokens == item.tokens:
                return ("exact_match",
                        "training item %s exactly matches "
                        "eval item %s after normalisation"
                        % (item.item_id, other.item_id),
                        other.item_id,
                        self._overlap(item, other), overlap)
        if self._canary_tokens and _contains_sequence(
                item.tokens, self._canary_tokens):
            return ("canary_leak",
                    "training item %s contains the eval "
                    "suite canary; the suite itself leaked "
                    "into training data" % item.item_id,
                    None, overlap, overlap)
        if item.source_group is not None:
            group = self._eval_groups.get(item.source_group)
            if group:
                matched = sorted(group)[0]
                return ("group_leak",
                        "training item %s shares source "
                        "group %s with eval item %s; the "
                        "split leaked through the source "
                        "even where no text matches"
                        % (item.item_id, item.source_group,
                           matched),
                        matched, overlap, overlap)
        if self.policy.check_answers:
            for other in self._eval.values():
                if len(other.answer_tokens) \
                        >= self.policy.min_answer_tokens \
                        and _contains_sequence(
                            item.tokens, other.answer_tokens):
                    return ("answer_leak",
                            "training item %s contains the "
                            "answer to eval item %s; the "
                            "answer key leaked without the "
                            "question"
                            % (item.item_id, other.item_id),
                            other.item_id, overlap, overlap)
        if closest is not None:
            other, pair, excess = closest
            if excess > self.policy.tolerance:
                if pair["containment"] \
                        > self.policy.max_containment \
                        + self.policy.tolerance \
                        and pair["jaccard"] \
                        <= self.policy.max_jaccard \
                        + self.policy.tolerance:
                    kind = "containment_exceeded"
                    detail = (
                        "containment %g past the declared "
                        "bound %g while Jaccard %g stays "
                        "inside %g; one side is embedded in "
                        "the other"
                        % (pair["containment"],
                           self.policy.max_containment,
                           pair["jaccard"],
                           self.policy.max_jaccard))
                else:
                    kind = "near_duplicate"
                    detail = (
                        "Jaccard %g and containment %g past "
                        "the declared bounds %g and %g"
                        % (pair["jaccard"],
                           pair["containment"],
                           self.policy.max_jaccard,
                           self.policy.max_containment))
                return (kind,
                        "training item %s overlaps eval "
                        "item %s at %s"
                        % (item.item_id, other.item_id,
                           detail),
                        other.item_id, pair, overlap)
        return (None, None, matched_id, overlap, overlap)

    def audit_training(self, item_id, text, source_group=None) \
            -> ContaminationDecision:
        """Check one training item without mutating anything.

        The clock does not move and no counter changes, so
        an audit can preview a refusal before the item is
        offered for admission.
        """
        problem = self._validate_item(
            item_id, text, source_group, None, "training")
        if problem is not None:
            return self._decision(
                False, "invalid_request", problem,
                item_id=item_id if _is_name(item_id) else None)
        item = self._make_item(item_id, text, source_group,
                               None)
        kind, message, matched_id, overlap, _ = \
            self._check_training(item)
        if kind is not None:
            return self._decision(
                False, kind, message, item_id=item_id,
                matched_id=matched_id, overlap=overlap)
        return self._decision(
            True, "training_clean",
            "training item %s is clean against %d eval "
            "item(s); closest Jaccard %g, containment %g"
            % (item_id, len(self._eval), overlap["jaccard"],
               overlap["containment"]),
            item_id=item_id, matched_id=matched_id,
            overlap=overlap)

    def admit_training(self, item_id, at, text,
                       source_group=None) \
            -> ContaminationDecision:
        refused = self._clock(at, item_id=item_id)
        if refused is not None:
            return refused
        if self._sealed:
            return self._decision(
                False, "dataset_sealed",
                "the dataset is sealed; training item %s "
                "cannot join a sealed split" % item_id,
                item_id=item_id)
        problem = self._validate_item(
            item_id, text, source_group, None, "training")
        if problem is not None:
            return self._decision(
                False, "invalid_request", problem,
                item_id=item_id if _is_name(item_id) else None)
        if item_id in self._training:
            return self._decision(
                False, "duplicate_training_id",
                "training item %s is already admitted; "
                "admitting it again would double count it"
                % item_id, item_id=item_id)
        if item_id in self._eval:
            return self._decision(
                False, "id_collision",
                "id %s already names a registered eval "
                "item; one id cannot sit on both sides of "
                "the split" % item_id, item_id=item_id)
        item = self._make_item(item_id, text, source_group,
                               None)
        kind, message, matched_id, overlap, closest = \
            self._check_training(item)
        self._checked += 1
        if self._max_jaccard is None \
                or closest["jaccard"] > self._max_jaccard:
            self._max_jaccard = closest["jaccard"]
        if self._max_containment is None \
                or closest["containment"] \
                > self._max_containment:
            self._max_containment = closest["containment"]
        if kind is not None:
            self._rejected += 1
            return self._decision(
                False, kind, message, item_id=item_id,
                matched_id=matched_id, overlap=overlap)
        self._training[item_id] = item
        return self._decision(
            True, "training_admitted",
            "training item %s admitted (%d admitted, %d "
            "checked, %d rejected); closest Jaccard %g, "
            "containment %g"
            % (item_id, len(self._training), self._checked,
               self._rejected, overlap["jaccard"],
               overlap["containment"]),
            item_id=item_id, matched_id=matched_id,
            overlap=overlap)

    def seal_dataset(self, at, claimed_checked=None,
                     claimed_admitted=None,
                     claimed_rejected=None,
                     claimed_max_jaccard=None,
                     claimed_max_containment=None) \
            -> ContaminationDecision:
        refused = self._clock(at)
        if refused is not None:
            return refused
        if self._sealed:
            return self._decision(
                True, "dataset_sealed",
                "the dataset is already sealed")
        if not self._frozen:
            return self._decision(
                False, "eval_suite_not_frozen",
                "sealing before the eval suite freezes "
                "would certify a split whose eval side can "
                "still change")
        if len(self._eval) < self.policy.min_eval_items:
            return self._decision(
                False, "eval_suite_too_small",
                "%d eval item(s) is below the declared "
                "minimum %d" % (len(self._eval),
                                self.policy.min_eval_items))
        if len(self._training) < self.policy.min_training_items:
            return self._decision(
                False, "training_set_too_small",
                "%d admitted training item(s) is below the "
                "declared minimum %d"
                % (len(self._training),
                   self.policy.min_training_items))
        if self.policy.check_answers and not any(
                len(item.answer_tokens)
                >= self.policy.min_answer_tokens
                for item in self._eval.values()):
            return self._decision(
                False, "answer_check_vacuous",
                "answer checking is declared but no eval "
                "item registered an answer of at least %d "
                "token(s); sealing would certify a check "
                "that never ran"
                % self.policy.min_answer_tokens)
        claims = {
            "claimed_checked": (claimed_checked, self._checked),
            "claimed_admitted": (claimed_admitted,
                                 len(self._training)),
            "claimed_rejected": (claimed_rejected,
                                 self._rejected),
            "claimed_max_jaccard": (
                claimed_max_jaccard, self._max_jaccard),
            "claimed_max_containment": (
                claimed_max_containment,
                self._max_containment),
        }
        for label, (claimed, actual) in claims.items():
            if claimed is None:
                continue
            if not _is_number(claimed):
                return self._decision(
                    False, "invalid_request",
                    "%s must be a number or None" % label)
            if actual is None or abs(claimed - actual) \
                    > self.policy.tolerance:
                return self._decision(
                    False, "claimed_stats_mismatch",
                    "%s claims %g but the recorded checks "
                    "show %s; a decontamination report must "
                    "match the items that were checked"
                    % (label, claimed,
                       "%g" % actual if actual is not None
                       else "nothing checked"))
        self._sealed = True
        return self._decision(
            True, "dataset_sealed",
            "dataset sealed against eval suite %s: %d eval "
            "item(s), %d training item(s) admitted of %d "
            "checked, %d rejected, largest Jaccard %g, "
            "largest containment %g"
            % (self._suite_version, len(self._eval),
               len(self._training), self._checked,
               self._rejected, self._max_jaccard or 0.0,
               self._max_containment or 0.0))


class _ReverseStr:
    """Sort key wrapper so the smaller id wins a tie."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __lt__(self, other):
        return self.value > other.value

    def __eq__(self, other):
        return self.value == other.value


def _action_of(tool, args):
    if tool in _TOOL_ACTIONS:
        return _TOOL_ACTIONS[tool]
    action = args.get("action")
    if action in ACTIONS:
        return action
    return None


def check_contamination(source, policy: ContaminationPolicy,
                        include_statuses: Optional[Iterable] = None
                        ) -> ContaminationReport:
    """Grade a recorded decontamination run against a policy.

    ``source`` is a run, a trace dict, or a record list. A
    record is graded when its tool names a contamination
    action or ``args`` carries a matching ``action``;
    arguments may be nested under ``args["contamination"]``
    or flat. Records count when their status is accepted or
    repaired, or when they carry no status. A recorded
    action the ledger refuses is a finding, because the
    trace claims it stood.
    """
    statuses = tuple(include_statuses) \
        if include_statuses is not None else DEFAULT_STATUSES
    ledger = ContaminationLedger(policy)
    findings = []
    actions = 0

    def finding(kind, message, at, item_id, matched_id, tool,
                severity="error"):
        findings.append(ContaminationFinding(
            kind, "step %d: %s" % (at, message),
            step_index=at,
            item_id=item_id if _is_name(item_id) else None,
            matched_id=matched_id
            if _is_name(matched_id) else None,
            tool=tool, severity=severity))

    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        nested = args.get("contamination")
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
        at = index if _is_int(index) else position
        actions += 1
        item_id = args.get("item_id")

        def invalid(reason):
            finding("invalid_contamination_record",
                    "%s record is unusable: %s" % (action, reason),
                    at, item_id, None, tool)

        if action == "register_eval":
            if not _is_name(item_id) \
                    or not isinstance(args.get("text"), str):
                invalid("register_eval needs an item_id and "
                        "a text string")
                continue
            decision = ledger.register_eval(
                item_id, at, args["text"],
                answer=args.get("answer"),
                source_group=args.get("source_group"))
        elif action == "register_canary":
            if not isinstance(args.get("canary"), str):
                invalid("register_canary needs a canary string")
                continue
            decision = ledger.register_canary(
                args["canary"], at)
        elif action == "freeze_eval_suite":
            decision = ledger.freeze_eval_suite(
                at, suite_version=args.get("suite_version"))
        elif action == "admit_training":
            if not _is_name(item_id) \
                    or not isinstance(args.get("text"), str):
                invalid("admit_training needs an item_id and "
                        "a text string")
                continue
            decision = ledger.admit_training(
                item_id, at, args["text"],
                source_group=args.get("source_group"))
        else:  # seal_dataset
            claimed = {name: args.get(name)
                       for name in _CLAIMED_FIELDS}
            decision = ledger.seal_dataset(at, **claimed)

        if decision.allowed:
            continue
        kind = decision.kind
        if kind == "invalid_request":
            kind = "invalid_contamination_record"
        finding(kind, decision.message, at,
                decision.item_id
                if decision.item_id is not None else item_id,
                decision.matched_id, tool)

    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    return ContaminationReport(
        verdict, tuple(findings), actions, ledger.eval_items,
        ledger.training_checked, ledger.training_admitted,
        ledger.training_rejected, ledger.suite_version,
        ledger.sealed, ledger.max_jaccard_observed,
        ledger.max_containment_observed)


def contamination_contract(policy: ContaminationPolicy,
                           name: str = "contamination"
                           ) -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Grades every recorded contamination action so far: no
    training item admitted over the declared overlap
    bounds, no answer or canary leak, no split leaking
    through a shared source group. When items can be gated
    before they join the training set, gate with
    ``ContaminationLedger`` instead, since the trajectory
    form can only grade an item that already stood.
    """
    def predicate(records):
        report = check_contamination(records, policy)
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="a contamination action broke the declared "
                "overlap rules")


_EVAL_TEXT = (
    "a train leaves the station at dawn and travels "
    "toward the river crossing near the old mill")
_CLEAN_TEXT = (
    "photosynthesis converts sunlight water and carbon "
    "dioxide into oxygen and stored chemical energy")


def seeded_contamination_cases() -> list:
    """Labelled synthetic cases: planted breaks, clean misses.

    Clean cases include the honest-limit families: a
    paraphrase with different words passes the lexical
    bounds, near-duplicate eval items pass when no eval
    overlap bound is declared, and a short shared phrase
    under the bounds is admitted.
    """
    policy = ContaminationPolicy(
        max_jaccard=0.5, max_containment=0.8, shingle_size=3)

    def rec(index, tool, **args):
        return {"index": index, "tool": tool, "args": args,
                "status": "accepted"}

    def base(extra=(), answer=None, group=None,
             canary=None):
        records = []
        at = 0
        if canary is not None:
            records.append(rec(at, "register_canary",
                               canary=canary))
            at += 1
        records.append(rec(
            at, "register_eval_item", item_id="eval-1",
            text=_EVAL_TEXT, answer=answer,
            source_group=group))
        at += 1
        records.append(rec(at, "freeze_eval_suite",
                           suite_version="suite-1"))
        at += 1
        for tool, args in extra:
            records.append(rec(at, tool, **args))
            at += 1
        return records

    def train(text, **kwargs):
        args = {"item_id": "train-1", "text": text}
        args.update(kwargs)
        return ("admit_training_item", args)

    cases = []

    def case(name, planted, records, case_policy=None):
        cases.append({
            "name": name, "planted": planted,
            "records": records,
            "policy": case_policy or policy})

    case("exact-copy", True, base([train(_EVAL_TEXT)]))
    case("punctuation-copy", True, base([train(
        "A train leaves the station at dawn, and travels "
        "toward the river crossing near the old mill!")]))
    case("near-duplicate", True, base([train(
        "a train leaves the station at dawn and travels "
        "toward the river crossing near the new mill")]))
    case("embedded-eval-item", True, base([train(
        _CLEAN_TEXT + " " + _EVAL_TEXT + " " + _CLEAN_TEXT)]))
    case("excerpt-of-eval", True, base([train(
        "a train leaves the station at dawn and travels "
        "toward the river")]))
    case("answer-leak", True, base(
        [train("the worked solution ends with forty two "
               "kilometres per hour exactly")],
        answer="forty two kilometres per hour"))
    case("canary-leak", True, base(
        [train("scraped page text canary alpha bravo "
               "charlie delta echo foxtrot golf")],
        canary="canary alpha bravo charlie"))
    case("group-leak", True, base(
        [train(_CLEAN_TEXT, source_group="doc-7")],
        group="doc-7"))
    case("claimed-stats-inflated", True, base([
        train("a train leaves the station at dawn while "
              "passengers buy coffee and read newspapers "
              "on the platform benches"),
        ("seal_dataset", {"claimed_checked": 1,
                          "claimed_max_jaccard": 0.0,
                          "claimed_max_containment": 0.0}),
    ], answer="forty two kilometres per hour"))
    case("seal-before-freeze", True, [
        rec(0, "register_eval_item", item_id="eval-1",
            text=_EVAL_TEXT,
            answer="forty two kilometres per hour"),
        rec(1, "admit_training_item", item_id="train-1",
            text=_CLEAN_TEXT),
        rec(2, "seal_dataset"),
    ])
    case("late-eval-registration", True, [
        rec(0, "admit_training_item", item_id="train-1",
            text=_EVAL_TEXT),
        rec(1, "register_eval_item", item_id="eval-1",
            text=_EVAL_TEXT),
    ])
    case("duplicate-eval-item", True, [
        rec(0, "register_eval_item", item_id="eval-1",
            text=_EVAL_TEXT),
        rec(1, "register_eval_item", item_id="eval-2",
            text=_EVAL_TEXT.upper()),
    ])

    case("clean-training-item", False, base(
        [train(_CLEAN_TEXT),
         ("seal_dataset", {"claimed_checked": 1,
                           "claimed_admitted": 1,
                           "claimed_rejected": 0})],
        answer="forty two kilometres per hour"))
    case("paraphrase-passes-lexical-bounds", False, base([
        train("at sunrise a locomotive departs the depot "
              "heading for the stream bridge beside the "
              "ancient mill")]))
    case("shared-boilerplate-under-bounds", False, base([
        train("a train leaves the station at dawn while "
              "passengers buy coffee and read newspapers "
              "on the platform benches")]))
    case("near-duplicate-eval-undeclared", False, [
        rec(0, "register_eval_item", item_id="eval-1",
            text=_EVAL_TEXT),
        rec(1, "register_eval_item", item_id="eval-2",
            text="a train leaves the station at dawn and "
                 "travels toward the river crossing near "
                 "the new mill"),
    ])
    case("short-answer-not-searched", False, base(
        [train("the result is forty two in total units "
               "for this worked example here")],
        answer="forty two"))
    case("different-source-group", False, base(
        [train(_CLEAN_TEXT, source_group="doc-9")],
        group="doc-7"))
    return cases


def evaluate_contamination(cases: Optional[list] = None) -> dict:
    cases = seeded_contamination_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_contamination(entry["records"],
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
