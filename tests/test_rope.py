import json
import math
import os
import tempfile
import unittest

from agent_loop_contracts import (
    RopeLedger,
    RopePolicy,
    apply_rope,
    check_rope,
    effective_position,
    evaluate_rope,
    relative_angles,
    rope_angles,
    rope_contract,
    rope_cos_sin,
    rope_frequencies,
    seeded_rope_cases,
)
from agent_loop_contracts.cli import main as cli_main

VECTOR = [1.0, 0.5, -0.25, 2.0, 0.75, -1.5, 0.125, 3.0]


def claims(position=5, **overrides):
    base = {
        "cache_offset": 5,
        "claimed_rotated": apply_rope(VECTOR, position),
        "claimed_angles": rope_angles(position, 8),
        "claimed_norm": math.sqrt(
            sum(v * v for v in VECTOR)),
        "claimed_effective_position": float(position),
    }
    cosines, sines = rope_cos_sin(position, 8)
    base["claimed_cos"] = cosines
    base["claimed_sin"] = sines
    base.update(overrides)
    return base


class TestPolicy(unittest.TestCase):
    def test_policy_defaults(self):
        policy = RopePolicy()
        self.assertEqual(policy.head_dim, 8)
        self.assertEqual(policy.rotary_dim, 8)
        self.assertEqual(policy.theta, 10000.0)
        self.assertEqual(policy.layout, "interleaved")

    def test_policy_rejects_odd_head_dim(self):
        with self.assertRaises(ValueError):
            RopePolicy(head_dim=7)

    def test_policy_rejects_rotary_above_head(self):
        with self.assertRaises(ValueError):
            RopePolicy(head_dim=8, rotary_dim=16)

    def test_policy_rejects_odd_rotary_dim(self):
        with self.assertRaises(ValueError):
            RopePolicy(rotary_dim=3)

    def test_policy_rejects_small_theta(self):
        with self.assertRaises(ValueError):
            RopePolicy(theta=1.0)

    def test_policy_rejects_bad_layout(self):
        with self.assertRaises(ValueError):
            RopePolicy(layout="diagonal")

    def test_policy_rejects_bad_scaling_mode(self):
        with self.assertRaises(ValueError):
            RopePolicy(scaling_mode="yarn")

    def test_policy_rejects_ntk_factor_below_one(self):
        with self.assertRaises(ValueError):
            RopePolicy(scaling_mode="ntk",
                       scaling_factor=0.5)

    def test_policy_rejects_negative_max_position(self):
        with self.assertRaises(ValueError):
            RopePolicy(max_position=-1)

    def test_policy_rejects_non_bool_switch(self):
        with self.assertRaises(ValueError):
            RopePolicy(pin_settings="yes")

    def test_policy_round_trip(self):
        policy = RopePolicy(
            head_dim=16, rotary_dim=8, theta=500.0,
            layout="half_split", scaling_mode="linear",
            scaling_factor=2.0, max_position=4096,
            require_cache_offset=True)
        again = RopePolicy.from_dict(policy.to_dict())
        self.assertEqual(again, policy)

    def test_policy_unknown_field_rejected(self):
        data = RopePolicy().to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            RopePolicy.from_dict(data)

    def test_policy_fingerprint_tamper_rejected(self):
        data = RopePolicy().to_dict()
        data["theta"] = 500.0
        with self.assertRaises(ValueError):
            RopePolicy.from_dict(data)


class TestArithmetic(unittest.TestCase):
    def test_frequencies_first_pair_is_one(self):
        freqs = rope_frequencies(8)
        self.assertEqual(len(freqs), 4)
        self.assertEqual(freqs[0], 1.0)
        self.assertTrue(all(
            a > b for a, b in zip(freqs, freqs[1:])))

    def test_frequencies_match_formula(self):
        freqs = rope_frequencies(8, theta=10000.0)
        self.assertAlmostEqual(
            freqs[1], 10000.0 ** -0.25)
        self.assertAlmostEqual(
            freqs[3], 10000.0 ** -0.75)

    def test_position_zero_is_identity(self):
        self.assertEqual(apply_rope(VECTOR, 0), VECTOR)

    def test_rotation_preserves_norm(self):
        rotated = apply_rope(VECTOR, 37)
        self.assertAlmostEqual(
            math.sqrt(sum(v * v for v in rotated)),
            math.sqrt(sum(v * v for v in VECTOR)))

    def test_half_split_differs_from_interleaved(self):
        self.assertNotEqual(
            apply_rope(VECTOR, 3),
            apply_rope(VECTOR, 3, layout="half_split"))

    def test_partial_rotary_passes_through(self):
        rotated = apply_rope(VECTOR, 3, rotary_dim=4)
        self.assertEqual(rotated[4:], VECTOR[4:])
        self.assertNotEqual(rotated[:4], VECTOR[:4])

    def test_linear_scaling_divides_position(self):
        self.assertEqual(
            effective_position(6, "linear", 2.0), 3.0)
        self.assertEqual(
            apply_rope(VECTOR, 6, scaling_mode="linear",
                       scaling_factor=2.0),
            apply_rope(VECTOR, 3))

    def test_ntk_stretches_slowest_pair(self):
        plain = rope_frequencies(8)
        ntk = rope_frequencies(8, scaling_mode="ntk",
                               scaling_factor=2.0)
        self.assertEqual(ntk[0], 1.0)
        self.assertLess(ntk[3], plain[3])

    def test_relative_angles_shift_invariant(self):
        for shifted, plain in zip(
                relative_angles(104, 99, 8),
                relative_angles(9, 4, 8)):
            self.assertAlmostEqual(shifted, plain)

    def test_relative_angles_sign(self):
        angles = relative_angles(4, 9, 8)
        self.assertTrue(all(a < 0 for a in angles))

    def test_cos_sin_unit_circle(self):
        cosines, sines = rope_cos_sin(11, 8)
        for cos, sin in zip(cosines, sines):
            self.assertAlmostEqual(
                cos * cos + sin * sin, 1.0)

    def test_apply_rope_rejects_nonfinite(self):
        with self.assertRaises(ValueError):
            apply_rope([float("inf")] * 8, 1)

    def test_apply_rope_rejects_bad_geometry(self):
        with self.assertRaises(ValueError):
            apply_rope(VECTOR, 1, rotary_dim=16)


class TestLedger(unittest.TestCase):
    def test_decode_token_accepted(self):
        ledger = RopeLedger(RopePolicy())
        decision = ledger.verify_token(
            0, "seq", 0, 5, VECTOR, **claims())
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.position, 5)
        self.assertEqual(decision.next_position, 6)

    def test_local_index_rotation_named(self):
        ledger = RopeLedger(RopePolicy())
        decision = ledger.verify_token(
            0, "seq", 0, 5, VECTOR,
            **claims(claimed_rotated=VECTOR))
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind,
                         "local_index_rotation")

    def test_position_offset_ignored_named(self):
        ledger = RopeLedger(RopePolicy())
        decision = ledger.verify_token(
            0, "seq", 0, 0, VECTOR, cache_offset=5)
        self.assertEqual(decision.kind,
                         "position_offset_ignored")

    def test_stale_position_rotation_named(self):
        ledger = RopeLedger(RopePolicy())
        ledger.verify_token(0, "seq", 0, 0, VECTOR)
        decision = ledger.verify_token(
            1, "seq", 1, 1, VECTOR,
            claimed_rotated=apply_rope(VECTOR, 0))
        self.assertEqual(decision.kind,
                         "stale_position_rotation")

    def test_reversed_direction_named(self):
        ledger = RopeLedger(RopePolicy())
        angles = rope_angles(2, 8)
        reversed_vector = []
        for pair in range(4):
            x, y = VECTOR[2 * pair], VECTOR[2 * pair + 1]
            cos = math.cos(angles[pair])
            sin = math.sin(angles[pair])
            reversed_vector += [x * cos + y * sin,
                                -x * sin + y * cos]
        decision = ledger.verify_token(
            0, "seq", 0, 2, VECTOR,
            claimed_rotated=reversed_vector)
        self.assertEqual(decision.kind,
                         "rotation_direction_reversed")

    def test_layout_rotation_named(self):
        ledger = RopeLedger(RopePolicy())
        decision = ledger.verify_token(
            0, "seq", 0, 2, VECTOR,
            claimed_rotated=apply_rope(
                VECTOR, 2, layout="half_split"))
        self.assertEqual(decision.kind,
                         "layout_mismatch_rotation")

    def test_scaling_ignored_rotation_named(self):
        policy = RopePolicy(scaling_mode="linear",
                            scaling_factor=2.0)
        ledger = RopeLedger(policy)
        decision = ledger.verify_token(
            0, "seq", 0, 6, VECTOR,
            claimed_rotated=apply_rope(VECTOR, 6))
        self.assertEqual(decision.kind,
                         "scaling_ignored_rotation")

    def test_norm_not_preserved_named(self):
        ledger = RopeLedger(RopePolicy())
        decision = ledger.verify_token(
            0, "seq", 0, 2, VECTOR,
            claimed_rotated=[2.0 * v for v in
                             apply_rope(VECTOR, 2)])
        self.assertEqual(decision.kind,
                         "norm_not_preserved")

    def test_position_gap_refused(self):
        ledger = RopeLedger(RopePolicy())
        ledger.verify_token(0, "seq", 0, 0, VECTOR)
        decision = ledger.verify_token(
            1, "seq", 1, 3, VECTOR)
        self.assertEqual(decision.kind, "position_gap")

    def test_position_repeat_refused(self):
        ledger = RopeLedger(RopePolicy())
        ledger.verify_token(0, "seq", 0, 0, VECTOR)
        decision = ledger.verify_token(
            1, "seq", 1, 0, VECTOR)
        self.assertEqual(decision.kind,
                         "position_regression")

    def test_beyond_context_refused(self):
        ledger = RopeLedger(RopePolicy(max_position=4))
        decision = ledger.verify_token(
            0, "seq", 0, 5, VECTOR, cache_offset=5)
        self.assertEqual(decision.kind,
                         "position_beyond_context")

    def test_theta_override_refused(self):
        ledger = RopeLedger(RopePolicy())
        decision = ledger.verify_token(
            0, "seq", 0, 2, VECTOR, theta=500.0)
        self.assertEqual(decision.kind, "theta_mismatch")

    def test_settings_change_refused(self):
        policy = RopePolicy(allow_theta_override=True)
        ledger = RopeLedger(policy)
        ledger.verify_token(0, "seq", 0, 0, VECTOR,
                            theta=500.0)
        decision = ledger.verify_token(
            1, "seq", 1, 1, VECTOR, theta=10000.0)
        self.assertEqual(decision.kind,
                         "settings_changed")

    def test_cos_sin_swapped_named(self):
        ledger = RopeLedger(RopePolicy())
        cosines, sines = rope_cos_sin(2, 8)
        decision = ledger.verify_token(
            0, "seq", 0, 2, VECTOR,
            claimed_cos=sines, claimed_sin=cosines)
        self.assertEqual(decision.kind, "cos_sin_swapped")

    def test_audit_does_not_mutate(self):
        ledger = RopeLedger(RopePolicy())
        decision = ledger.audit_token(
            0, "seq", 0, 5, VECTOR, **claims())
        self.assertTrue(decision.allowed)
        self.assertEqual(ledger.tokens, 0)
        decision = ledger.verify_token(
            0, "seq", 0, 5, VECTOR, **claims())
        self.assertTrue(decision.allowed)
        self.assertEqual(ledger.tokens, 1)

    def test_finish_claims_checked(self):
        ledger = RopeLedger(RopePolicy())
        ledger.verify_token(0, "seq", 0, 5, VECTOR,
                            cache_offset=5)
        decision = ledger.verify_finish(
            1, "seq", claimed_tokens=1,
            claimed_last_position=5,
            claimed_next_position=6)
        self.assertTrue(decision.allowed)
        self.assertTrue(decision.finished)

    def test_finish_next_position_mismatch(self):
        ledger = RopeLedger(RopePolicy())
        ledger.verify_token(0, "seq", 0, 5, VECTOR,
                            cache_offset=5)
        decision = ledger.verify_finish(
            1, "seq", claimed_next_position=1)
        self.assertEqual(
            decision.kind,
            "claimed_next_position_mismatch")

    def test_token_after_finish_refused(self):
        ledger = RopeLedger(RopePolicy())
        ledger.verify_token(0, "seq", 0, 0, VECTOR)
        ledger.verify_finish(1, "seq")
        decision = ledger.verify_token(
            2, "seq", 1, 1, VECTOR)
        self.assertEqual(decision.kind,
                         "sequence_finished")

    def test_step_regression_refused(self):
        ledger = RopeLedger(RopePolicy())
        ledger.verify_token(3, "seq", 0, 0, VECTOR)
        decision = ledger.verify_token(
            2, "seq", 1, 1, VECTOR)
        self.assertEqual(decision.kind, "step_regression")

    def test_invalid_sequence_id_refused(self):
        ledger = RopeLedger(RopePolicy())
        decision = ledger.verify_token(
            0, "", 0, 0, VECTOR)
        self.assertEqual(decision.kind,
                         "invalid_sequence_id")

    def test_vector_length_refused(self):
        ledger = RopeLedger(RopePolicy())
        decision = ledger.verify_token(
            0, "seq", 0, 0, [1.0, 2.0])
        self.assertEqual(decision.kind,
                         "vector_length_mismatch")


class TestTraceGrading(unittest.TestCase):
    def test_check_rope_clean_trace(self):
        records = [
            {"tool": "rope_token",
             "args": {"at": 0, "sequence_id": "seq",
                      "index": 0, "position": 5,
                      "vector": VECTOR, **claims()}},
            {"tool": "rope_finish",
             "args": {"at": 1, "sequence_id": "seq",
                      "claimed_tokens": 1,
                      "claimed_next_position": 6}},
        ]
        report = check_rope(records, RopePolicy())
        self.assertTrue(report.ok)
        self.assertEqual(report.tokens, 1)
        self.assertEqual(report.finished_sequences, 1)

    def test_check_rope_nested_args(self):
        records = [
            {"tool": "step",
             "args": {"action": "token",
                      "rope": {"sequence_id": "seq",
                               "index": 0, "position": 0,
                               "vector": VECTOR}}},
        ]
        report = check_rope(records, RopePolicy())
        self.assertTrue(report.ok)

    def test_check_rope_ignores_other_tools(self):
        records = [{"tool": "publish", "args": {}}]
        report = check_rope(records, RopePolicy())
        self.assertTrue(report.ok)
        self.assertEqual(report.records_checked, 0)

    def test_rope_contract_predicate(self):
        contract = rope_contract(RopePolicy())
        records = [
            {"tool": "rope_token",
             "args": {"sequence_id": "seq", "index": 0,
                      "position": 5, "vector": VECTOR,
                      "cache_offset": 5,
                      "claimed_rotated": VECTOR}},
        ]
        result = contract.predicate(records)
        self.assertIsInstance(result, str)
        self.assertIn("local_index_rotation", result)

    def test_seeded_cases_all_caught(self):
        result = evaluate_rope()
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertGreaterEqual(result["caught"], 40)
        self.assertGreaterEqual(result["clean"], 12)

    def test_seeded_kinds_named(self):
        for case in seeded_rope_cases():
            if not case["planted"]:
                continue
            report = check_rope(case["records"],
                                case["policy"])
            self.assertIn(case["kind"], report.kinds(),
                          case["name"])

    def test_report_summary_and_dict(self):
        report = check_rope([], RopePolicy())
        self.assertIn("verdict: ok", report.summary())
        self.assertTrue(report.to_dict()["ok"])


class TestCli(unittest.TestCase):
    def _trace_file(self, records):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False)
        json.dump(records, handle)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_cli_rope_clean(self):
        path = self._trace_file([
            {"tool": "rope_token",
             "args": {"sequence_id": "seq", "index": 0,
                      "position": 0, "vector": VECTOR}},
            {"tool": "rope_finish",
             "args": {"sequence_id": "seq",
                      "claimed_tokens": 1}},
        ])
        self.assertEqual(cli_main(["rope", path]), 0)

    def test_cli_rope_violation(self):
        path = self._trace_file([
            {"tool": "rope_token",
             "args": {"sequence_id": "seq", "index": 0,
                      "position": 5, "vector": VECTOR,
                      "cache_offset": 5,
                      "claimed_rotated": VECTOR}},
        ])
        self.assertEqual(
            cli_main(["rope", path,
                      "--require-cache-offset"]), 1)

    def test_cli_rope_json_and_options(self):
        path = self._trace_file([
            {"tool": "rope_token",
             "args": {"sequence_id": "seq", "index": 0,
                      "position": 6, "vector": VECTOR,
                      "claimed_rotated": apply_rope(
                          VECTOR, 6,
                          scaling_mode="linear",
                          scaling_factor=2.0)}},
        ])
        code = cli_main([
            "rope", path, "--scaling-mode", "linear",
            "--scaling-factor", "2", "--max-position",
            "4096", "--require-claimed-rotated",
            "--json"])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
