import unittest

from agent_loop_contracts import (
    CheckpointManifest,
    CheckpointPart,
    TrainingCheckpointLedger,
    TrainingCheckpointPolicy,
    check_training_checkpoint,
    evaluate_training_checkpoint,
    seeded_training_checkpoint_cases,
    training_checkpoint_contract,
)


def policy(**overrides):
    kwargs = {
        "grad_accumulation_steps": 4,
        "rng_streams": ("data", "dropout"),
        "mixed_precision": True,
        "data_samples_per_micro_step": 32,
    }
    kwargs.update(overrides)
    return TrainingCheckpointPolicy(**kwargs)


def parts(micro_step=2, fresh=False):
    entries = [
        {"name": "model", "checksum": "m100", "version": 3,
         "fresh": fresh},
        {"name": "optimizer", "checksum": "o100", "version": 2,
         "fresh": fresh},
        {"name": "lr_scheduler", "checksum": "s100",
         "fresh": fresh},
        {"name": "data_cursor", "checksum": "d100",
         "fresh": fresh},
        {"name": "rng:data", "checksum": "rd100",
         "fresh": fresh},
        {"name": "rng:dropout", "checksum": "rt100",
         "fresh": fresh},
        {"name": "grad_scaler", "checksum": "g100",
         "fresh": fresh},
    ]
    if micro_step > 0:
        entries.append(
            {"name": "partial_gradients", "checksum": "p100",
             "fresh": fresh})
    return entries


def ledger(pol=None):
    gate = TrainingCheckpointLedger(pol or policy())
    decision = gate.record_checkpoint(
        "ckpt-100", 0, 100, parts(), 100, (100 * 4 + 2) * 32,
        micro_step=2)
    assert decision.allowed, decision.message
    return gate


def resume(gate, presented=None, **overrides):
    kwargs = {
        "resume_id": "resume-1",
        "checkpoint_id": "ckpt-100",
        "at": 10,
        "claimed_step": 100,
        "parts": parts() if presented is None else presented,
        "lr_schedule_step": 100,
        "data_cursor": (100 * 4 + 2) * 32,
        "micro_step": 2,
    }
    kwargs.update(overrides)
    return gate.propose_resume(**kwargs)


def without(entries, name):
    return [p for p in entries if p["name"] != name]


def mutated(entries, name, **changes):
    return [dict(p, **changes) if p["name"] == name else p
            for p in entries]


class PolicyTests(unittest.TestCase):
    def test_accumulation_required_and_bounded(self):
        with self.assertRaises(ValueError):
            TrainingCheckpointPolicy(grad_accumulation_steps=0)
        with self.assertRaises(ValueError):
            TrainingCheckpointPolicy(grad_accumulation_steps=True)
        with self.assertRaises(TypeError):
            TrainingCheckpointPolicy()

    def test_repeated_names_refused(self):
        with self.assertRaises(ValueError):
            policy(rng_streams=("data", "data"))
        with self.assertRaises(ValueError):
            policy(required_parts=("model", "model"))

    def test_policy_round_trip_and_fingerprint(self):
        original = policy()
        restored = TrainingCheckpointPolicy.from_dict(
            original.to_dict())
        self.assertEqual(restored, original)
        tampered = original.to_dict()
        tampered["mixed_precision"] = False
        with self.assertRaises(ValueError):
            TrainingCheckpointPolicy.from_dict(tampered)
        with self.assertRaises(ValueError):
            TrainingCheckpointPolicy.from_dict(
                {"grad_accumulation_steps": 4, "surprise": 1})

    def test_required_names_expand(self):
        names = policy().required_part_names(2)
        self.assertIn("rng:data", names)
        self.assertIn("grad_scaler", names)
        self.assertIn("partial_gradients", names)
        self.assertNotIn(
            "partial_gradients",
            policy().required_part_names(0))


class LedgerTests(unittest.TestCase):
    def test_faithful_resume_accepted(self):
        decision = resume(ledger())
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.parts_matched, 8)
        self.assertEqual(decision.parts_required, 8)
        self.assertEqual(decision.step, 100)

    def test_missing_optimizer_refused(self):
        decision = resume(ledger(), without(parts(), "optimizer"))
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "missing_required_part")
        self.assertEqual(decision.findings[0].part, "optimizer")

    def test_checksum_mismatch_refused(self):
        decision = resume(
            ledger(), mutated(parts(), "model", checksum="m999"))
        self.assertEqual(decision.kind, "checksum_mismatch")

    def test_version_mismatch_refused(self):
        decision = resume(
            ledger(), mutated(parts(), "optimizer", version=1))
        self.assertEqual(decision.kind, "version_mismatch")

    def test_missing_rng_stream_refused(self):
        decision = resume(
            ledger(), without(parts(), "rng:dropout"))
        self.assertEqual(decision.kind, "missing_rng_stream")

    def test_missing_scaler_under_mixed_precision_refused(self):
        decision = resume(
            ledger(), without(parts(), "grad_scaler"))
        self.assertEqual(decision.kind, "missing_grad_scaler")

    def test_missing_partial_gradients_refused(self):
        decision = resume(
            ledger(), without(parts(), "partial_gradients"))
        self.assertEqual(
            decision.kind, "missing_partial_gradients")

    def test_micro_step_out_of_range_refused(self):
        decision = resume(ledger(), micro_step=4)
        self.assertEqual(
            decision.kind, "micro_step_out_of_range")

    def test_micro_step_mismatch_refused(self):
        decision = resume(
            ledger(), micro_step=1,
            data_cursor=(100 * 4 + 1) * 32)
        self.assertEqual(decision.kind, "micro_step_mismatch")

    def test_lr_schedule_restart_refused(self):
        decision = resume(ledger(), lr_schedule_step=0)
        self.assertEqual(
            decision.kind, "lr_schedule_step_mismatch")

    def test_data_cursor_rewind_refused(self):
        decision = resume(ledger(), data_cursor=0)
        self.assertEqual(decision.kind, "data_cursor_mismatch")

    def test_claimed_step_mismatch_refused(self):
        decision = resume(
            ledger(), claimed_step=101, lr_schedule_step=101,
            data_cursor=(101 * 4 + 2) * 32)
        self.assertEqual(decision.kind, "claimed_step_mismatch")

    def test_silent_reset_refused(self):
        decision = resume(
            ledger(), mutated(parts(), "optimizer", fresh=True))
        self.assertEqual(decision.kind, "silent_reset")

    def test_unexpected_part_refused(self):
        decision = resume(ledger(), parts() + [
            {"name": "ema", "checksum": "e100"}])
        self.assertEqual(decision.kind, "unexpected_part")

    def test_conflicting_part_refused(self):
        decision = resume(ledger(), parts() + [
            {"name": "model", "checksum": "m999", "version": 3}])
        self.assertEqual(decision.kind, "conflicting_part")

    def test_unknown_checkpoint_refused(self):
        decision = resume(ledger(), checkpoint_id="ckpt-999")
        self.assertEqual(decision.kind, "unknown_checkpoint")

    def test_duplicate_ids_refused(self):
        gate = ledger()
        again = gate.record_checkpoint(
            "ckpt-100", 1, 100, parts(), 100,
            (100 * 4 + 2) * 32, micro_step=2)
        self.assertEqual(again.kind, "duplicate_checkpoint_id")
        self.assertTrue(resume(gate).allowed)
        second = resume(gate, at=11)
        self.assertEqual(second.kind, "duplicate_resume_id")

    def test_manifest_inconsistency_refused_at_record(self):
        gate = TrainingCheckpointLedger(policy())
        decision = gate.record_checkpoint(
            "ckpt-100", 0, 100, parts(), 99,
            (100 * 4 + 2) * 32, micro_step=2)
        self.assertFalse(decision.allowed)
        self.assertEqual(
            decision.kind, "lr_schedule_step_mismatch")
        self.assertEqual(gate.recorded, 0)

    def test_step_zero_fresh_parts_accepted(self):
        gate = TrainingCheckpointLedger(policy())
        recorded = gate.record_checkpoint(
            "ckpt-0", 0, 0, parts(0, fresh=True), 0, 0,
            micro_step=0)
        self.assertTrue(recorded.allowed)
        decision = gate.propose_resume(
            "resume-0", "ckpt-0", 1, 0, parts(0, fresh=True),
            0, 0, micro_step=0)
        self.assertTrue(decision.allowed)

    def test_audit_does_not_mutate(self):
        gate = ledger()
        decision = gate.audit_resume(
            "resume-1", "ckpt-100", 10, 100,
            without(parts(), "optimizer"), 100,
            (100 * 4 + 2) * 32, micro_step=2)
        self.assertFalse(decision.allowed)
        self.assertEqual(gate.checked, 0)
        self.assertEqual(gate.rejected, 0)
        self.assertTrue(resume(gate).allowed)

    def test_refusal_mutates_only_counters(self):
        gate = ledger()
        resume(gate, without(parts(), "optimizer"))
        self.assertEqual(gate.checked, 1)
        self.assertEqual(gate.rejected, 1)
        self.assertEqual(gate.accepted, 0)
        self.assertTrue(resume(
            gate, resume_id="resume-2", at=11).allowed)

    def test_step_regression_refused(self):
        gate = ledger()
        decision = resume(gate, at=0)
        self.assertTrue(decision.allowed)
        regressed = gate.record_checkpoint(
            "ckpt-200", 0, 200, parts(), 200,
            (200 * 4 + 2) * 32, micro_step=2)
        # at=0 equals the last step, so this records; a
        # genuinely earlier step is refused below.
        self.assertTrue(regressed.allowed)
        gate2 = ledger()
        resume(gate2, at=50)
        late = resume(gate2, resume_id="resume-2", at=49)
        self.assertEqual(late.kind, "step_regression")

    def test_undeclared_bounds_pass_unjudged(self):
        pol = policy(rng_streams=(), mixed_precision=False,
                     data_samples_per_micro_step=None)
        presented = without(
            without(without(parts(), "rng:data"),
                    "rng:dropout"),
            "grad_scaler")
        gate = TrainingCheckpointLedger(pol)
        recorded = gate.record_checkpoint(
            "ckpt-100", 0, 100, presented, 100, 12345,
            micro_step=2)
        self.assertTrue(recorded.allowed)
        decision = gate.propose_resume(
            "resume-1", "ckpt-100", 10, 100, presented, 100,
            12345, micro_step=2)
        self.assertTrue(decision.allowed)

    def test_cursor_checked_against_manifest_without_rate(self):
        pol = policy(data_samples_per_micro_step=None)
        gate = TrainingCheckpointLedger(pol)
        gate.record_checkpoint(
            "ckpt-100", 0, 100, parts(), 100, 12345,
            micro_step=2)
        decision = gate.propose_resume(
            "resume-1", "ckpt-100", 10, 100, parts(), 100,
            12000, micro_step=2)
        self.assertEqual(decision.kind, "data_cursor_mismatch")

    def test_part_objects_accepted(self):
        gate = TrainingCheckpointLedger(policy())
        objects = [CheckpointPart(**p) for p in parts()]
        recorded = gate.record_checkpoint(
            "ckpt-100", 0, 100, objects, 100,
            (100 * 4 + 2) * 32, micro_step=2)
        self.assertTrue(recorded.allowed)
        manifest = gate.manifests[0]
        self.assertIsInstance(manifest, CheckpointManifest)
        self.assertEqual(manifest.to_dict()["step"], 100)


class RecordGradingTests(unittest.TestCase):
    def test_seeded_cases(self):
        result = evaluate_training_checkpoint()
        self.assertEqual(result["caught"], 18)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 7)
        for case in seeded_training_checkpoint_cases():
            report = check_training_checkpoint(
                case["records"], case["policy"])
            if case["planted"]:
                self.assertFalse(report.ok, case["name"])
                self.assertIn(case["kind"], report.kinds(),
                              case["name"])
            else:
                self.assertTrue(report.ok, case["name"])

    def test_action_records_and_nesting(self):
        records = [
            {"tool": "train", "args": {
                "action": "record",
                "training_checkpoint": {
                    "checkpoint_id": "ckpt-100", "at": 0,
                    "step": 100, "parts": parts(),
                    "lr_schedule_step": 100,
                    "data_cursor": (100 * 4 + 2) * 32,
                    "micro_step": 2}}},
            {"tool": "train", "args": {
                "action": "resume", "resume_id": "resume-1",
                "checkpoint_id": "ckpt-100", "at": 10,
                "claimed_step": 100,
                "parts": without(parts(), "optimizer"),
                "lr_schedule_step": 100,
                "data_cursor": (100 * 4 + 2) * 32,
                "micro_step": 2}},
        ]
        report = check_training_checkpoint(records, policy())
        self.assertFalse(report.ok)
        self.assertIn("missing_required_part", report.kinds())
        self.assertEqual(report.checkpoints_recorded, 1)
        self.assertEqual(report.resumes_rejected, 1)

    def test_contract_packages_grading(self):
        contract = training_checkpoint_contract(policy())
        clean = seeded_training_checkpoint_cases()[-1]
        self.assertTrue(
            contract.predicate(clean["records"]) is True)
        planted = seeded_training_checkpoint_cases()[0]
        verdict = contract.predicate(planted["records"])
        self.assertIn("missing_required_part", verdict)

    def test_invalid_record_reported(self):
        records = [{"tool": "record_training_checkpoint",
                    "args": {"checkpoint_id": "ckpt-1"}}]
        report = check_training_checkpoint(records, policy())
        self.assertFalse(report.ok)
        self.assertTrue(report.kinds())


if __name__ == "__main__":
    unittest.main()
