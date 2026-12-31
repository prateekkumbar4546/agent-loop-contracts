"""Training checkpoint fidelity contract example.

A checkpoint at step 100, partway through a gradient
accumulation window of 4 with 2 micro steps done, is
recorded with model, optimiser, schedule, data cursor,
two RNG streams, scaler, and partial gradient parts. A
resume that drops the optimiser, presents the optimiser
as fresh state, or rewinds the data cursor is refused by
name. A faithful resume is accepted. The seeded cases
then grade the planted breaks.
"""

from agent_loop_contracts import (
    TrainingCheckpointLedger,
    TrainingCheckpointPolicy,
    evaluate_training_checkpoint,
)

CURSOR = (100 * 4 + 2) * 32


def parts():
    return [
        {"name": "model", "checksum": "m100", "version": 3},
        {"name": "optimizer", "checksum": "o100", "version": 2},
        {"name": "lr_scheduler", "checksum": "s100"},
        {"name": "data_cursor", "checksum": "d100"},
        {"name": "rng:data", "checksum": "rd100"},
        {"name": "rng:dropout", "checksum": "rt100"},
        {"name": "grad_scaler", "checksum": "g100"},
        {"name": "partial_gradients", "checksum": "p100"},
    ]


def build():
    ledger = TrainingCheckpointLedger(
        TrainingCheckpointPolicy(
            grad_accumulation_steps=4,
            rng_streams=("data", "dropout"),
            mixed_precision=True,
            data_samples_per_micro_step=32))
    ledger.record_checkpoint(
        "ckpt-100", 0, 100, parts(), 100, CURSOR, micro_step=2)
    return ledger


def main():
    ledger = build()
    dropped = [p for p in parts() if p["name"] != "optimizer"]
    decision = ledger.propose_resume(
        "resume-1", "ckpt-100", 10, 100, dropped, 100,
        CURSOR, micro_step=2)
    print("optimiser dropped: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    reset = [dict(p, fresh=True) if p["name"] == "optimizer"
             else p for p in parts()]
    decision = ledger.propose_resume(
        "resume-2", "ckpt-100", 11, 100, reset, 100,
        CURSOR, micro_step=2)
    print("optimiser reset: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    decision = ledger.propose_resume(
        "resume-3", "ckpt-100", 12, 100, parts(), 100, 0,
        micro_step=2)
    print("data cursor rewound: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    accepted = ledger.propose_resume(
        "resume-4", "ckpt-100", 13, 100, parts(), 100,
        CURSOR, micro_step=2)
    print("faithful resume: allowed=%s [%s] matched %d of %d "
          "required parts at step %d"
          % (accepted.allowed, accepted.kind,
             accepted.parts_matched, accepted.parts_required,
             accepted.step))
    print("seeded:", evaluate_training_checkpoint())


if __name__ == "__main__":
    main()
