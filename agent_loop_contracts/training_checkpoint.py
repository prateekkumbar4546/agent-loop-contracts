"""Training checkpoint fidelity contracts.

A training run that restarts from a checkpoint can look
resumed while quietly being a different run. The model
weights load and the optimiser state does not, so momentum
restarts from zero at a step where the loss curve says it
should not. The learning rate schedule restarts or skips,
so the resumed run trains at a rate the schedule never
chose for that step. The data cursor rewinds or jumps, so
samples are replayed or never seen. A checkpoint taken
partway through gradient accumulation loses the partial
gradients, so the next optimiser step is computed from
fewer micro batches than the accumulation count claims.
The gradient scaler state is dropped under mixed
precision, so the loss scale restarts and early resumed
steps overflow or underflow. An RNG stream is reseeded
instead of restored, so dropout and data order diverge
from the run that was checkpointed. Each failure is
silent because training continues and the loss still
moves.

The mechanism here is a checkpoint manifest checked at
resume time. A policy declares the state parts a resume
must present, the gradient accumulation count, the RNG
streams that must be restored, whether mixed precision
makes scaler state required, and how the data cursor and
the learning rate schedule step relate to the global
step. A manifest records the global step, every state
part with its checksum and format version, the schedule
step, the data cursor, and the partial accumulation
micro step. A resume proposal must present every required
part matching the manifest exactly, present scaler state
when mixed precision is declared, present RNG state for
every declared stream, present the partial gradients
when the micro step is above zero, keep the schedule
step and data cursor consistent with the global step,
and claim the step the manifest records. A part that
claims fresh initial state at a step above zero is a
silent reset and is refused by name.

``TrainingCheckpointPolicy`` declares the shape. The
gradient accumulation count is required, because a micro
step bound is meaningless without the count its owner
chose; required parts, RNG streams, mixed precision,
samples per micro step, schedule steps per global step,
and whether extra parts may appear are declared
switches, and what the policy does not declare is not
judged: with no RNG streams declared, no RNG part is
required, and with no samples per micro step declared,
the data cursor is checked against the manifest only.
Policies serialise with ``to_dict`` and ``from_dict``,
unknown fields rejected, fingerprint verified against
contents.

``TrainingCheckpointLedger`` is the live gate.
``record_checkpoint`` validates a manifest for internal
consistency and stores it. ``propose_resume`` checks one
resume against the recorded manifest and either accepts
it or refuses it naming every break found.
``audit_resume`` runs the same check without mutating
anything. Refusals mutate nothing except the checked and
rejected counters a refusal is supposed to move, and the
step clock only moves forward.

``check_training_checkpoint`` grades a recorded run,
trace, or record list after the fact. Records name
``record_training_checkpoint`` or
``propose_training_resume``, or carry an ``action`` of
record or resume in ``args``, nested under
``args["training_checkpoint"]`` or flat, with the
manifest or proposal nested or flat. Findings name the
failure, and ``training_checkpoint_contract`` packages
the grading as a trajectory contract.

Honest limits. Checksums prove identity to the manifest,
not that the manifest itself was correct. A manifest
recorded with the wrong checksum for the optimiser, a
data cursor that was already wrong when recorded in a
way the declared arithmetic cannot see, or a schedule
step consistently recorded and presented at the wrong
value all pass here, because the resume faithfully
matches a consistently wrong manifest. The arithmetic
checks catch only the inconsistencies the policy
declares: an undeclared samples per micro step means a
rewound cursor that matches the manifest passes, and a
schedule that steps per micro batch needs its declared
rate to match that choice or faithful resumes are
refused. Part names, checksums, versions, and the fresh
flag are trusted as recorded; a part relabelled with the
right name and checksum but the wrong contents, or a
reset part that does not declare itself fresh and
carries a copied checksum, is invisible here. Binding
checksums to the actual state bytes, and the manifest to
the run that produced it, is the caller's storage
problem. Nothing here judges whether resuming at all is
wise, whether the checkpoint was taken at a good step,
or whether the training configuration changed between
checkpoint and resume beyond the parts the policy names.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_REQUIRED_PARTS = (
    "model", "optimizer", "lr_scheduler", "data_cursor")
SCALER_PART = "grad_scaler"
PARTIAL_GRADIENTS_PART = "partial_gradients"
RNG_PREFIX = "rng:"
ACTIONS = ("record", "resume")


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


def _name_tuple(value: Any, label: str) -> tuple:
    if isinstance(value, str):
        value = (value,)
    try:
        names = tuple(value)
    except TypeError:
        raise ValueError("%s must be a tuple of names" % label)
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError(
                "%s entries must be non-empty strings" % label)
    if len(set(names)) != len(names):
        raise ValueError("%s must not repeat a name" % label)
    return names


@dataclass(frozen=True)
class TrainingCheckpointPolicy:
    """The declared checkpoint shape for one training run.

    ``grad_accumulation_steps`` bounds the partial
    accumulation micro step to ``0 <= micro < steps`` and
    makes the partial gradients part required whenever
    the micro step is above zero. ``required_parts`` names
    the state parts every manifest and resume must
    present. ``rng_streams`` names the RNG streams that
    must each appear as an ``rng:<stream>`` part.
    ``mixed_precision`` makes the ``grad_scaler`` part
    required. ``data_samples_per_micro_step``, when
    declared, pins the data cursor to
    ``(step * accumulation + micro) * samples``.
    ``lr_steps_per_global_step`` pins the schedule step
    to ``step * rate``. ``allow_extra_parts`` permits
    parts beyond the required set, counted either way.
    """

    grad_accumulation_steps: int
    required_parts: tuple = DEFAULT_REQUIRED_PARTS
    rng_streams: tuple = ()
    mixed_precision: bool = False
    data_samples_per_micro_step: Optional[int] = None
    lr_steps_per_global_step: int = 1
    allow_extra_parts: bool = False

    def __post_init__(self):
        if not _is_int(self.grad_accumulation_steps) \
                or self.grad_accumulation_steps < 1:
            raise ValueError(
                "grad_accumulation_steps must be an integer >= 1")
        object.__setattr__(
            self, "required_parts",
            _name_tuple(self.required_parts, "required_parts"))
        object.__setattr__(
            self, "rng_streams",
            _name_tuple(self.rng_streams, "rng_streams"))
        for label in ("mixed_precision", "allow_extra_parts"):
            if not isinstance(getattr(self, label), bool):
                raise ValueError("%s must be a bool" % label)
        if self.data_samples_per_micro_step is not None and (
                not _is_int(self.data_samples_per_micro_step)
                or self.data_samples_per_micro_step < 1):
            raise ValueError(
                "data_samples_per_micro_step must be an "
                "integer >= 1 or None")
        if not _is_int(self.lr_steps_per_global_step) \
                or self.lr_steps_per_global_step < 1:
            raise ValueError(
                "lr_steps_per_global_step must be an integer >= 1")

    def required_part_names(self, micro_step: int) -> tuple:
        names = list(self.required_parts)
        for stream in self.rng_streams:
            names.append(RNG_PREFIX + stream)
        if self.mixed_precision:
            names.append(SCALER_PART)
        if _is_int(micro_step) and micro_step > 0:
            names.append(PARTIAL_GRADIENTS_PART)
        seen = []
        for name in names:
            if name not in seen:
                seen.append(name)
        return tuple(seen)

    def _contents(self) -> dict:
        return {
            "grad_accumulation_steps":
                self.grad_accumulation_steps,
            "required_parts": list(self.required_parts),
            "rng_streams": list(self.rng_streams),
            "mixed_precision": self.mixed_precision,
            "data_samples_per_micro_step":
                self.data_samples_per_micro_step,
            "lr_steps_per_global_step":
                self.lr_steps_per_global_step,
            "allow_extra_parts": self.allow_extra_parts,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "TrainingCheckpointPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(grad_accumulation_steps=1)._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        if "grad_accumulation_steps" not in data:
            raise ValueError(
                "policy needs grad_accumulation_steps")
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != _fingerprint(
                contents):
            raise ValueError(
                "policy fingerprint does not match its contents")
        contents["required_parts"] = tuple(
            contents["required_parts"])
        contents["rng_streams"] = tuple(contents["rng_streams"])
        return cls(**contents)


@dataclass(frozen=True)
class CheckpointPart:
    """One state part, as recorded or as presented.

    ``fresh`` claims the part holds newly initialised
    state rather than restored state. At a step above
    zero that is a silent reset; at step zero it is the
    honest state of a run that has not started.
    """

    name: str
    checksum: str
    version: int = 1
    fresh: bool = False

    def to_dict(self) -> dict:
        return {"name": self.name, "checksum": self.checksum,
                "version": self.version, "fresh": self.fresh}


@dataclass(frozen=True)
class CheckpointManifest:
    """One recorded checkpoint, as the ledger holds it."""

    checkpoint_id: str
    step: int
    parts: tuple
    lr_schedule_step: int
    data_cursor: int
    micro_step: int = 0

    def part_map(self) -> dict:
        return {part.name: part for part in self.parts}

    def to_dict(self) -> dict:
        return {"checkpoint_id": self.checkpoint_id,
                "step": self.step,
                "parts": [p.to_dict() for p in self.parts],
                "lr_schedule_step": self.lr_schedule_step,
                "data_cursor": self.data_cursor,
                "micro_step": self.micro_step}


@dataclass(frozen=True)
class TrainingCheckpointFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    checkpoint_id: Optional[str] = None
    part: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "checkpoint_id": self.checkpoint_id,
                "part": self.part, "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class TrainingCheckpointDecision:
    """The verdict for one checkpoint or resume action.

    ``parts_presented`` counts distinct part names in the
    manifest or proposal, ``parts_required`` counts the
    required set at the recorded micro step, and
    ``parts_matched`` counts presented parts matching the
    manifest exactly on a resume, so a refusal reports
    exactly what was found.
    """

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    checkpoint_id: Optional[str] = None
    resume_id: Optional[str] = None
    step: Optional[int] = None
    parts_presented: int = 0
    parts_required: int = 0
    parts_matched: int = 0
    checkpoints_recorded: int = 0
    resumes_checked: int = 0
    resumes_accepted: int = 0
    resumes_rejected: int = 0

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "findings": [f.to_dict() for f in self.findings],
                "checkpoint_id": self.checkpoint_id,
                "resume_id": self.resume_id, "step": self.step,
                "parts_presented": self.parts_presented,
                "parts_required": self.parts_required,
                "parts_matched": self.parts_matched,
                "checkpoints_recorded":
                    self.checkpoints_recorded,
                "resumes_checked": self.resumes_checked,
                "resumes_accepted": self.resumes_accepted,
                "resumes_rejected": self.resumes_rejected}


@dataclass
class TrainingCheckpointReport:
    verdict: str
    findings: tuple = ()
    actions_checked: int = 0
    checkpoints_recorded: int = 0
    resumes_checked: int = 0
    resumes_accepted: int = 0
    resumes_rejected: int = 0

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
                "checkpoints_recorded":
                    self.checkpoints_recorded,
                "resumes_checked": self.resumes_checked,
                "resumes_accepted": self.resumes_accepted,
                "resumes_rejected": self.resumes_rejected}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "actions checked: %d, checkpoints recorded: %d, "
            "resumes checked: %d, accepted: %d, "
            "rejected: %d" % (
                self.actions_checked, self.checkpoints_recorded,
                self.resumes_checked, self.resumes_accepted,
                self.resumes_rejected),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


def _as_part(entry: Any) -> CheckpointPart:
    if isinstance(entry, CheckpointPart):
        return entry
    if isinstance(entry, dict):
        return CheckpointPart(
            name=entry.get("name"),
            checksum=entry.get("checksum"),
            version=entry.get("version", 1),
            fresh=entry.get("fresh", False))
    raise ValueError(
        "parts must be CheckpointPart or dict, got %r"
        % type(entry).__name__)


def _missing_kind(name: str) -> str:
    if name == SCALER_PART:
        return "missing_grad_scaler"
    if name == PARTIAL_GRADIENTS_PART:
        return "missing_partial_gradients"
    if name.startswith(RNG_PREFIX):
        return "missing_rng_stream"
    return "missing_required_part"


class TrainingCheckpointLedger:
    """The live gate for training checkpoint resumes.

    Every method takes the current step index as ``at``;
    the clock only moves forward. Manifests are recorded
    once and checked for internal consistency at record
    time, and every resume is checked against the
    recorded manifest, never against the proposal's own
    claims about what the checkpoint held.
    """

    def __init__(self, policy: TrainingCheckpointPolicy):
        if not isinstance(policy, TrainingCheckpointPolicy):
            raise ValueError(
                "policy must be a TrainingCheckpointPolicy")
        self.policy = policy
        self._manifests: dict = {}
        self._resumes: set = set()
        self._last_step: Optional[int] = None
        self.recorded = 0
        self.checked = 0
        self.accepted = 0
        self.rejected = 0

    @property
    def manifests(self) -> tuple:
        return tuple(self._manifests.values())

    def _decision(self, allowed, kind, message, **kw):
        return TrainingCheckpointDecision(
            allowed=allowed, kind=kind, message=message,
            checkpoints_recorded=self.recorded,
            resumes_checked=self.checked,
            resumes_accepted=self.accepted,
            resumes_rejected=self.rejected, **kw)

    def _clock(self, at: int) -> Optional[TrainingCheckpointFinding]:
        if not _is_int(at) or at < 0:
            raise ValueError("at must be an integer step >= 0")
        if self._last_step is not None and at < self._last_step:
            return TrainingCheckpointFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at)
        self._last_step = at
        return None

    def _part_map(self, parts, at, checkpoint_id, subject):
        """Validate a part list. Returns (findings, by_name)."""
        findings = []
        by_name: dict = {}
        for entry in [_as_part(p) for p in parts]:
            if not isinstance(entry.name, str) or not entry.name \
                    or not isinstance(entry.checksum, str) \
                    or not entry.checksum \
                    or not _is_int(entry.version) \
                    or entry.version < 1 \
                    or not isinstance(entry.fresh, bool):
                findings.append(TrainingCheckpointFinding(
                    "invalid_part",
                    "%s presents a part without a usable name, "
                    "checksum, version, or fresh flag (%r); "
                    "every part must name what it holds"
                    % (subject, entry.name),
                    step_index=at, checkpoint_id=checkpoint_id,
                    part=entry.name if isinstance(
                        entry.name, str) else None))
                continue
            if entry.name in by_name:
                first = by_name[entry.name]
                if first == entry:
                    findings.append(TrainingCheckpointFinding(
                        "duplicate_part",
                        "%s presents part %r twice identically; "
                        "each part must be named once"
                        % (subject, entry.name),
                        step_index=at,
                        checkpoint_id=checkpoint_id,
                        part=entry.name))
                else:
                    findings.append(TrainingCheckpointFinding(
                        "conflicting_part",
                        "%s presents part %r twice with "
                        "different claims (checksum %r version "
                        "%d and checksum %r version %d); the "
                        "resume cannot hold both"
                        % (subject, entry.name, first.checksum,
                           first.version, entry.checksum,
                           entry.version),
                        step_index=at,
                        checkpoint_id=checkpoint_id,
                        part=entry.name))
                continue
            by_name[entry.name] = entry
        return findings, by_name

    def _shape_findings(self, at, checkpoint_id, subject, step,
                        micro_step, lr_schedule_step,
                        data_cursor, by_name):
        """Checks shared by a manifest and a resume proposal."""
        findings = []
        for label, value in (("step", step),
                             ("micro_step", micro_step),
                             ("lr_schedule_step",
                              lr_schedule_step),
                             ("data_cursor", data_cursor)):
            if not _is_int(value) or value < 0:
                findings.append(TrainingCheckpointFinding(
                    "invalid_checkpoint_state",
                    "%s claims %s %r; it must be an integer "
                    ">= 0" % (subject, label, value),
                    step_index=at, checkpoint_id=checkpoint_id))
        if findings:
            return findings
        accum = self.policy.grad_accumulation_steps
        if micro_step >= accum:
            findings.append(TrainingCheckpointFinding(
                "micro_step_out_of_range",
                "%s claims micro step %d with %d accumulation "
                "steps; the micro step must satisfy "
                "0 <= micro < %d, because a full accumulation "
                "window is an optimiser step, not a partial "
                "one" % (subject, micro_step, accum, accum),
                step_index=at, checkpoint_id=checkpoint_id))
        required = self.policy.required_part_names(micro_step)
        for name in required:
            if name not in by_name:
                findings.append(TrainingCheckpointFinding(
                    _missing_kind(name),
                    "%s does not present required part %r at "
                    "step %d with micro step %d; a resume "
                    "without it is a different run"
                    % (subject, name, step, micro_step),
                    step_index=at, checkpoint_id=checkpoint_id,
                    part=name))
        if not self.policy.allow_extra_parts:
            for name in by_name:
                if name not in required:
                    findings.append(TrainingCheckpointFinding(
                        "unexpected_part",
                        "%s presents part %r, which the policy "
                        "does not require at micro step %d; "
                        "undeclared state does not ride along "
                        "silently" % (subject, name, micro_step),
                        step_index=at,
                        checkpoint_id=checkpoint_id, part=name))
        for part in by_name.values():
            if part.fresh and step > 0:
                findings.append(TrainingCheckpointFinding(
                    "silent_reset",
                    "%s presents part %r as fresh initial "
                    "state at step %d; state that restarts "
                    "while the step count continues is a "
                    "silent reset" % (subject, part.name, step),
                    step_index=at, checkpoint_id=checkpoint_id,
                    part=part.name))
        expected_lr = step * self.policy.lr_steps_per_global_step
        if lr_schedule_step != expected_lr:
            findings.append(TrainingCheckpointFinding(
                "lr_schedule_step_mismatch",
                "%s claims learning rate schedule step %d at "
                "global step %d; the declared rate of %d "
                "schedule steps per global step expects %d, "
                "and a schedule that restarts or skips "
                "trains at a rate nobody chose for this step"
                % (subject, lr_schedule_step, step,
                   self.policy.lr_steps_per_global_step,
                   expected_lr),
                step_index=at, checkpoint_id=checkpoint_id))
        samples = self.policy.data_samples_per_micro_step
        if samples is not None:
            expected_cursor = (
                step * accum + micro_step) * samples
            if data_cursor != expected_cursor:
                findings.append(TrainingCheckpointFinding(
                    "data_cursor_mismatch",
                    "%s claims data cursor %d at global step "
                    "%d with micro step %d; %d samples per "
                    "micro step expects cursor %d, and a "
                    "cursor that rewinds or jumps replays or "
                    "skips samples"
                    % (subject, data_cursor, step, micro_step,
                       samples, expected_cursor),
                    step_index=at, checkpoint_id=checkpoint_id))
        return findings

    def record_checkpoint(self, checkpoint_id: str, at: int,
                          step: int, parts: Iterable,
                          lr_schedule_step: int,
                          data_cursor: int,
                          micro_step: int = 0
                          ) -> TrainingCheckpointDecision:
        if not isinstance(checkpoint_id, str) \
                or not checkpoint_id:
            raise ValueError(
                "checkpoint_id must be a non-empty string")
        finding = self._clock(at)
        if finding is not None:
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), checkpoint_id=checkpoint_id)
        if checkpoint_id in self._manifests:
            finding = TrainingCheckpointFinding(
                "duplicate_checkpoint_id",
                "checkpoint %r was already recorded; each "
                "checkpoint needs its own id so a resume "
                "names exactly one manifest" % checkpoint_id,
                step_index=at, checkpoint_id=checkpoint_id)
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), checkpoint_id=checkpoint_id)
        findings, by_name = self._part_map(
            parts, at, checkpoint_id, "manifest")
        findings.extend(self._shape_findings(
            at, checkpoint_id, "manifest", step, micro_step,
            lr_schedule_step, data_cursor, by_name))
        required = self.policy.required_part_names(
            micro_step if _is_int(micro_step) else 0)
        if findings:
            return self._decision(
                False, findings[0].kind, findings[0].message,
                findings=tuple(findings),
                checkpoint_id=checkpoint_id,
                step=step if _is_int(step) else None,
                parts_presented=len(by_name),
                parts_required=len(required))
        manifest = CheckpointManifest(
            checkpoint_id, step, tuple(by_name.values()),
            lr_schedule_step, data_cursor, micro_step)
        self._manifests[checkpoint_id] = manifest
        self.recorded += 1
        return self._decision(
            True, "recorded",
            "checkpoint %r recorded at step %d with %d "
            "parts, micro step %d"
            % (checkpoint_id, step, len(by_name), micro_step),
            checkpoint_id=checkpoint_id, step=step,
            parts_presented=len(by_name),
            parts_required=len(required),
            parts_matched=len(by_name))

    def _evaluate_resume(self, resume_id, checkpoint_id, at,
                         claimed_step, parts, lr_schedule_step,
                         data_cursor, micro_step):
        """Grade one proposal. Returns (findings, stats)."""
        manifest = self._manifests.get(checkpoint_id)
        if manifest is None:
            finding = TrainingCheckpointFinding(
                "unknown_checkpoint",
                "resume %r names checkpoint %r, which was "
                "never recorded; a resume is checked against "
                "a manifest, not against its own claims"
                % (resume_id, checkpoint_id),
                step_index=at, checkpoint_id=checkpoint_id)
            return [finding], {"presented": 0, "required": 0,
                               "matched": 0, "step": None}
        findings, by_name = self._part_map(
            parts, at, checkpoint_id, "resume")
        required = self.policy.required_part_names(
            manifest.micro_step)
        stats = {"presented": len(by_name),
                 "required": len(required), "matched": 0,
                 "step": manifest.step}
        if not _is_int(claimed_step) \
                or claimed_step != manifest.step:
            findings.append(TrainingCheckpointFinding(
                "claimed_step_mismatch",
                "resume claims step %r; checkpoint %r "
                "records step %d, and the resumed run "
                "continues from the recorded step or not "
                "at all" % (claimed_step, checkpoint_id,
                            manifest.step),
                step_index=at, checkpoint_id=checkpoint_id))
        shape_step = claimed_step if _is_int(claimed_step) \
            and claimed_step >= 0 else manifest.step
        findings.extend(self._shape_findings(
            at, checkpoint_id, "resume", shape_step,
            micro_step, lr_schedule_step, data_cursor, by_name))
        if _is_int(micro_step) \
                and micro_step != manifest.micro_step \
                and micro_step < self.policy \
                .grad_accumulation_steps:
            findings.append(TrainingCheckpointFinding(
                "micro_step_mismatch",
                "resume claims micro step %d; checkpoint %r "
                "records micro step %d of %d accumulation "
                "steps, and the partial window is part of "
                "the state"
                % (micro_step, checkpoint_id,
                   manifest.micro_step,
                   self.policy.grad_accumulation_steps),
                step_index=at, checkpoint_id=checkpoint_id))
        if _is_int(lr_schedule_step) \
                and lr_schedule_step == shape_step \
                * self.policy.lr_steps_per_global_step \
                and lr_schedule_step != manifest.lr_schedule_step:
            findings.append(TrainingCheckpointFinding(
                "lr_schedule_step_mismatch",
                "resume claims learning rate schedule step "
                "%d; checkpoint %r records %d"
                % (lr_schedule_step, checkpoint_id,
                   manifest.lr_schedule_step),
                step_index=at, checkpoint_id=checkpoint_id))
        if _is_int(data_cursor) \
                and data_cursor != manifest.data_cursor \
                and not any(f.kind == "data_cursor_mismatch"
                            for f in findings):
            findings.append(TrainingCheckpointFinding(
                "data_cursor_mismatch",
                "resume claims data cursor %d; checkpoint "
                "%r records %d, and the cursor resumes "
                "where the checkpoint left it"
                % (data_cursor, checkpoint_id,
                   manifest.data_cursor),
                step_index=at, checkpoint_id=checkpoint_id))
        recorded = manifest.part_map()
        matched = 0
        for name, part in by_name.items():
            expected = recorded.get(name)
            if expected is None:
                if self.policy.allow_extra_parts \
                        and name not in required:
                    continue
                if not any(f.kind == "unexpected_part"
                           and f.part == name
                           for f in findings):
                    findings.append(TrainingCheckpointFinding(
                        "unexpected_part",
                        "resume presents part %r, which "
                        "checkpoint %r does not record"
                        % (name, checkpoint_id),
                        step_index=at,
                        checkpoint_id=checkpoint_id, part=name))
                continue
            faithful = True
            if part.checksum != expected.checksum:
                findings.append(TrainingCheckpointFinding(
                    "checksum_mismatch",
                    "resume presents part %r with checksum "
                    "%r; checkpoint %r records %r, and a "
                    "part that does not match the manifest "
                    "is not the checkpointed state"
                    % (name, part.checksum, checkpoint_id,
                       expected.checksum),
                    step_index=at, checkpoint_id=checkpoint_id,
                    part=name))
                faithful = False
            if part.version != expected.version:
                findings.append(TrainingCheckpointFinding(
                    "version_mismatch",
                    "resume presents part %r at format "
                    "version %d; checkpoint %r records "
                    "version %d"
                    % (name, part.version, checkpoint_id,
                       expected.version),
                    step_index=at, checkpoint_id=checkpoint_id,
                    part=name))
                faithful = False
            if faithful and not part.fresh:
                matched += 1
            elif faithful and manifest.step == 0:
                matched += 1
        for name in recorded:
            if name not in by_name and name not in required:
                findings.append(TrainingCheckpointFinding(
                    "missing_required_part",
                    "resume does not present part %r recorded "
                    "in checkpoint %r; every recorded part "
                    "resumes or the resume is partial"
                    % (name, checkpoint_id),
                    step_index=at, checkpoint_id=checkpoint_id,
                    part=name))
        stats["matched"] = matched
        return findings, stats

    def audit_resume(self, resume_id: str, checkpoint_id: str,
                     at: int, claimed_step: int,
                     parts: Iterable, lr_schedule_step: int,
                     data_cursor: int, micro_step: int = 0
                     ) -> TrainingCheckpointDecision:
        """Grade a proposal without mutating anything."""
        findings, stats = self._evaluate_resume(
            resume_id, checkpoint_id, at, claimed_step, parts,
            lr_schedule_step, data_cursor, micro_step)
        allowed = not findings
        return self._decision(
            allowed,
            "accepted" if allowed else findings[0].kind,
            "resume %r matches checkpoint %r at step %s "
            "with %d of %d required parts"
            % (resume_id, checkpoint_id, stats["step"],
               stats["matched"], stats["required"])
            if allowed else findings[0].message,
            findings=tuple(findings),
            checkpoint_id=checkpoint_id, resume_id=resume_id,
            step=stats["step"],
            parts_presented=stats["presented"],
            parts_required=stats["required"],
            parts_matched=stats["matched"])

    def propose_resume(self, resume_id: str, checkpoint_id: str,
                       at: int, claimed_step: int,
                       parts: Iterable, lr_schedule_step: int,
                       data_cursor: int, micro_step: int = 0
                       ) -> TrainingCheckpointDecision:
        if not isinstance(resume_id, str) or not resume_id:
            raise ValueError("resume_id must be a non-empty string")
        finding = self._clock(at)
        self.checked += 1
        if finding is not None:
            self.rejected += 1
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), checkpoint_id=checkpoint_id,
                resume_id=resume_id)
        if resume_id in self._resumes:
            self.rejected += 1
            finding = TrainingCheckpointFinding(
                "duplicate_resume_id",
                "resume %r was already proposed; each resume "
                "needs its own id" % resume_id,
                step_index=at, checkpoint_id=checkpoint_id)
            return self._decision(
                False, finding.kind, finding.message,
                findings=(finding,), checkpoint_id=checkpoint_id,
                resume_id=resume_id)
        findings, stats = self._evaluate_resume(
            resume_id, checkpoint_id, at, claimed_step, parts,
            lr_schedule_step, data_cursor, micro_step)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind, findings[0].message,
                findings=tuple(findings),
                checkpoint_id=checkpoint_id, resume_id=resume_id,
                step=stats["step"],
                parts_presented=stats["presented"],
                parts_required=stats["required"],
                parts_matched=stats["matched"])
        self._resumes.add(resume_id)
        self.accepted += 1
        return self._decision(
            True, "accepted",
            "resume %r accepted: checkpoint %r at step %d, "
            "%d of %d required parts matched exactly, "
            "micro step %d"
            % (resume_id, checkpoint_id, stats["step"],
               stats["matched"], stats["required"], micro_step),
            checkpoint_id=checkpoint_id, resume_id=resume_id,
            step=stats["step"],
            parts_presented=stats["presented"],
            parts_required=stats["required"],
            parts_matched=stats["matched"])


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    for key in ("training_checkpoint", "manifest", "proposal"):
        nested = args.get(key)
        if isinstance(nested, dict):
            merged.update(nested)
    return merged


def check_training_checkpoint(
        source: Any, policy: TrainingCheckpointPolicy,
        ) -> TrainingCheckpointReport:
    """Grade a recorded run against checkpoint rules."""
    ledger = TrainingCheckpointLedger(policy)
    findings: list = []
    actions = 0
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = args.get("action")
        if tool == "record_training_checkpoint":
            action = "record"
        elif tool == "propose_training_resume":
            action = "resume"
        if action not in ACTIONS:
            continue
        actions += 1
        at = args.get("at", args.get("step_index", index))
        try:
            if action == "record":
                decision = ledger.record_checkpoint(
                    args.get("checkpoint_id"), at,
                    args.get("step"), args.get("parts") or [],
                    args.get("lr_schedule_step"),
                    args.get("data_cursor"),
                    micro_step=args.get("micro_step", 0))
            else:
                decision = ledger.propose_resume(
                    args.get("resume_id"),
                    args.get("checkpoint_id"), at,
                    args.get("claimed_step"),
                    args.get("parts") or [],
                    args.get("lr_schedule_step"),
                    args.get("data_cursor"),
                    micro_step=args.get("micro_step", 0))
        except (ValueError, TypeError) as exc:
            findings.append(TrainingCheckpointFinding(
                "invalid_training_checkpoint_record",
                "record %d is not a valid %s action: %s"
                % (index, action, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(TrainingCheckpointFinding(
                finding.kind, finding.message,
                step_index=index,
                checkpoint_id=finding.checkpoint_id,
                part=finding.part, tool=tool,
                severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) else "violation"
    return TrainingCheckpointReport(
        verdict=verdict, findings=tuple(findings),
        actions_checked=actions,
        checkpoints_recorded=ledger.recorded,
        resumes_checked=ledger.checked,
        resumes_accepted=ledger.accepted,
        resumes_rejected=ledger.rejected)


def training_checkpoint_contract(
        policy: TrainingCheckpointPolicy,
        name: str = "training-checkpoint-fidelity",
        severity: str = "error") -> TrajectoryContract:
    """Package checkpoint grading as a trajectory contract."""
    def predicate(records):
        report = check_training_checkpoint(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("training checkpoint fidelity broken at step "
                "%s [%s]: %s" % (first.step_index, first.kind,
                                  first.message))
    return TrajectoryContract(name, predicate, severity=severity)


def _seed_policy(**overrides):
    kwargs = {
        "grad_accumulation_steps": 4,
        "rng_streams": ("data", "dropout"),
        "mixed_precision": True,
        "data_samples_per_micro_step": 32,
    }
    kwargs.update(overrides)
    return TrainingCheckpointPolicy(**kwargs)


def _seed_parts(micro_step=2, fresh=False, extra=()):
    parts = [
        {"name": "model", "checksum": "m100", "version": 3,
         "fresh": fresh},
        {"name": "optimizer", "checksum": "o100", "version": 2,
         "fresh": fresh},
        {"name": "lr_scheduler", "checksum": "s100",
         "version": 1, "fresh": fresh},
        {"name": "data_cursor", "checksum": "d100",
         "version": 1, "fresh": fresh},
        {"name": "rng:data", "checksum": "rd100", "version": 1,
         "fresh": fresh},
        {"name": "rng:dropout", "checksum": "rt100",
         "version": 1, "fresh": fresh},
        {"name": "grad_scaler", "checksum": "g100",
         "version": 1, "fresh": fresh},
    ]
    if micro_step > 0:
        parts.append(
            {"name": "partial_gradients", "checksum": "p100",
             "version": 1, "fresh": fresh})
    parts.extend(extra)
    return parts


def _seed_records(proposal_parts=None, manifest_parts=None,
                  manifest_step=100, manifest_micro=2,
                  claimed_step=100, proposal_micro=2,
                  manifest_lr=None, proposal_lr=None,
                  manifest_cursor=None, proposal_cursor=None,
                  checkpoint_id="ckpt-100",
                  resume_checkpoint_id=None, extra_records=()):
    accum = 4
    samples = 32
    if manifest_lr is None:
        manifest_lr = manifest_step
    if proposal_lr is None:
        proposal_lr = claimed_step
    if manifest_cursor is None:
        manifest_cursor = (
            manifest_step * accum + manifest_micro) * samples
    if proposal_cursor is None:
        proposal_cursor = (
            claimed_step * accum + proposal_micro) * samples \
            if _is_int(claimed_step) else manifest_cursor
    records = [
        {"tool": "record_training_checkpoint", "args": {
            "checkpoint_id": checkpoint_id, "at": 0,
            "step": manifest_step,
            "parts": manifest_parts if manifest_parts is not None
            else _seed_parts(manifest_micro),
            "lr_schedule_step": manifest_lr,
            "data_cursor": manifest_cursor,
            "micro_step": manifest_micro}},
    ]
    records.extend(extra_records)
    records.append(
        {"tool": "propose_training_resume", "args": {
            "resume_id": "resume-1",
            "checkpoint_id": resume_checkpoint_id
            or checkpoint_id,
            "at": 10, "claimed_step": claimed_step,
            "parts": proposal_parts if proposal_parts is not None
            else _seed_parts(proposal_micro),
            "lr_schedule_step": proposal_lr,
            "data_cursor": proposal_cursor,
            "micro_step": proposal_micro}})
    return records


def seeded_training_checkpoint_cases() -> list:
    """Planted checkpoint breaks and clean near misses.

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

    def without(parts, name):
        return [p for p in parts if p["name"] != name]

    def mutated(parts, name, **changes):
        out = []
        for part in parts:
            if part["name"] == name:
                part = dict(part, **changes)
            out.append(part)
        return out

    faithful = _seed_parts(2)
    planted("missing-optimizer", "missing_required_part",
            _seed_records(without(faithful, "optimizer")))
    planted("model-checksum-mismatch", "checksum_mismatch",
            _seed_records(mutated(
                faithful, "model", checksum="m999")))
    planted("optimizer-version-mismatch", "version_mismatch",
            _seed_records(mutated(
                faithful, "optimizer", version=1)))
    planted("missing-rng-stream", "missing_rng_stream",
            _seed_records(without(faithful, "rng:dropout")))
    planted("missing-grad-scaler", "missing_grad_scaler",
            _seed_records(without(faithful, "grad_scaler")))
    planted("missing-partial-gradients",
            "missing_partial_gradients",
            _seed_records(without(
                faithful, "partial_gradients")))
    planted("micro-step-out-of-range",
            "micro_step_out_of_range",
            _seed_records(proposal_micro=4,
                          proposal_cursor=(100 * 4 + 4) * 32))
    planted("micro-step-mismatch", "micro_step_mismatch",
            _seed_records(proposal_micro=1))
    planted("lr-schedule-restarted",
            "lr_schedule_step_mismatch",
            _seed_records(proposal_lr=0))
    planted("data-cursor-rewound", "data_cursor_mismatch",
            _seed_records(proposal_cursor=0))
    planted("claimed-step-ahead", "claimed_step_mismatch",
            _seed_records(claimed_step=101))
    planted("optimizer-silent-reset", "silent_reset",
            _seed_records(mutated(
                faithful, "optimizer", fresh=True)))
    planted("unexpected-part", "unexpected_part",
            _seed_records(faithful + [
                {"name": "ema", "checksum": "e100",
                 "version": 1}]))
    planted("conflicting-part", "conflicting_part",
            _seed_records(faithful + [
                {"name": "model", "checksum": "m999",
                 "version": 3}]))
    planted("manifest-missing-optimizer",
            "missing_required_part",
            _seed_records(
                manifest_parts=without(faithful, "optimizer")))
    planted("manifest-lr-inconsistent",
            "lr_schedule_step_mismatch",
            _seed_records(manifest_lr=99))
    planted("manifest-cursor-inconsistent",
            "data_cursor_mismatch",
            _seed_records(manifest_cursor=12000,
                          proposal_cursor=12000))
    planted("unknown-checkpoint", "unknown_checkpoint",
            _seed_records(resume_checkpoint_id="ckpt-999"))

    clean("faithful-resume", _seed_records())
    clean("micro-step-zero-no-partial",
          _seed_records(manifest_micro=0, proposal_micro=0))
    clean("step-zero-fresh-parts",
          _seed_records(
              manifest_step=0, manifest_micro=0,
              claimed_step=0, proposal_micro=0,
              manifest_parts=_seed_parts(0, fresh=True),
              proposal_parts=_seed_parts(0, fresh=True)))
    clean("extra-part-allowed-by-policy",
          _seed_records(
              manifest_parts=_seed_parts(2, extra=[
                  {"name": "ema", "checksum": "e100",
                   "version": 1}]),
              proposal_parts=_seed_parts(2, extra=[
                  {"name": "ema", "checksum": "e100",
                   "version": 1}])),
          _seed_policy(allow_extra_parts=True))
    clean("no-mixed-precision-no-scaler",
          _seed_records(
              manifest_parts=without(faithful, "grad_scaler"),
              proposal_parts=without(faithful, "grad_scaler")),
          _seed_policy(mixed_precision=False))
    clean("no-rng-streams-declared",
          _seed_records(
              manifest_parts=without(
                  without(faithful, "rng:data"),
                  "rng:dropout"),
              proposal_parts=without(
                  without(faithful, "rng:data"),
                  "rng:dropout")),
          _seed_policy(rng_streams=()))
    clean("second-resume-same-checkpoint",
          _seed_records() + [
              {"tool": "propose_training_resume", "args": {
                  "resume_id": "resume-2",
                  "checkpoint_id": "ckpt-100", "at": 20,
                  "claimed_step": 100,
                  "parts": _seed_parts(2),
                  "lr_schedule_step": 100,
                  "data_cursor": (100 * 4 + 2) * 32,
                  "micro_step": 2}}])
    return cases


def evaluate_training_checkpoint(
        cases: Optional[list] = None) -> dict:
    cases = (seeded_training_checkpoint_cases()
             if cases is None else cases)
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_training_checkpoint(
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
            "false_positives": false_positives, "clean": clean}
