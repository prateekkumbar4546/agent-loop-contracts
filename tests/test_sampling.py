import json
import math
import os
import tempfile
import unittest

from agent_loop_contracts import (
    SamplingLedger,
    SamplingPolicy,
    adjusted_logits,
    check_sampling,
    entropy,
    evaluate_sampling,
    inverse_cdf_choice,
    kept_tokens,
    renormalised,
    sampling_contract,
    seeded_sampling_cases,
    softmax_probabilities,
)
from agent_loop_contracts.cli import main as cli_main

LOGITS = {0: 2.0, 1: 1.0, 2: 0.0, 3: -1.0}


def probs(temperature=1.0, logits=None):
    return softmax_probabilities(
        LOGITS if logits is None else logits, temperature)


class TestPolicy(unittest.TestCase):
    def test_policy_defaults(self):
        policy = SamplingPolicy()
        self.assertTrue(policy.allow_greedy)
        self.assertEqual(policy.max_temperature, 2.0)

    def test_policy_rejects_bad_vocab(self):
        with self.assertRaises(ValueError):
            SamplingPolicy(vocab_size=0)

    def test_full_vocabulary_needs_vocab_size(self):
        with self.assertRaises(ValueError):
            SamplingPolicy(require_full_vocabulary=True)

    def test_policy_rejects_repeated_banned(self):
        with self.assertRaises(ValueError):
            SamplingPolicy(banned_token_ids=(1, 1))

    def test_policy_rejects_banned_outside_vocab(self):
        with self.assertRaises(ValueError):
            SamplingPolicy(vocab_size=4,
                           banned_token_ids=(4,))

    def test_policy_rejects_inverted_temperatures(self):
        with self.assertRaises(ValueError):
            SamplingPolicy(min_temperature=2.0,
                           max_temperature=1.0)

    def test_policy_rejects_banned_eos(self):
        with self.assertRaises(ValueError):
            SamplingPolicy(banned_token_ids=(3,),
                           eos_token_id=3)

    def test_policy_round_trips(self):
        original = SamplingPolicy(
            vocab_size=8, banned_token_ids=(3, 1),
            eos_token_id=0, pinned_model_id="m",
            max_entropy=1.5)
        restored = SamplingPolicy.from_dict(
            original.to_dict())
        self.assertEqual(restored, original)
        self.assertEqual(restored.banned_token_ids, (1, 3))

    def test_policy_rejects_unknown_field(self):
        data = SamplingPolicy().to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            SamplingPolicy.from_dict(data)

    def test_policy_rejects_tampered_fingerprint(self):
        data = SamplingPolicy().to_dict()
        data["max_temperature"] = 9.0
        with self.assertRaises(ValueError):
            SamplingPolicy.from_dict(data)


class TestArithmetic(unittest.TestCase):
    def test_softmax_matches_hand_computation(self):
        weights = {t: math.exp(v) for t, v in LOGITS.items()}
        total = sum(weights.values())
        for token, value in probs().items():
            self.assertAlmostEqual(
                value, weights[token] / total)

    def test_softmax_sums_to_one(self):
        self.assertAlmostEqual(sum(probs(0.7).values()), 1.0)

    def test_temperature_sharpens(self):
        self.assertGreater(probs(0.5)[0], probs(1.0)[0])
        self.assertGreater(probs(1.0)[0], probs(2.0)[0])

    def test_greedy_softmax_is_degenerate(self):
        result = softmax_probabilities(LOGITS, 0)
        self.assertEqual(result[0], 1.0)
        self.assertEqual(sum(result.values()), 1.0)

    def test_nucleus_is_smallest_reaching_prefix(self):
        full = probs()
        self.assertEqual(kept_tokens(full, top_p=0.64), [0])
        self.assertEqual(kept_tokens(full, top_p=0.65),
                         [0, 1])
        self.assertEqual(kept_tokens(full, top_p=0.9),
                         [0, 1, 2])

    def test_top_k_then_top_p_then_min_p(self):
        full = probs()
        self.assertEqual(kept_tokens(full, top_k=3),
                         [0, 1, 2])
        self.assertEqual(
            kept_tokens(full, top_k=3, top_p=0.8), [0, 1])
        self.assertEqual(kept_tokens(full, min_p=0.2),
                         [0, 1])

    def test_min_p_at_exact_ratio_keeps_token(self):
        full = probs()
        kept = kept_tokens(full, min_p=full[1] / full[0])
        self.assertEqual(kept, [0, 1])

    def test_ties_break_to_lowest_token_id(self):
        full = softmax_probabilities({2: 1.0, 1: 1.0, 0: 0.0})
        self.assertEqual(kept_tokens(full, top_k=2), [1, 2])

    def test_renormalised_sums_to_one(self):
        result = renormalised(probs(), [0, 1])
        self.assertAlmostEqual(sum(result.values()), 1.0)
        self.assertAlmostEqual(
            result[0], probs()[0] / (probs()[0] + probs()[1]))

    def test_entropy_of_fair_coin(self):
        self.assertAlmostEqual(
            entropy({0: 0.5, 1: 0.5}), math.log(2))

    def test_entropy_of_certain_outcome_is_zero(self):
        self.assertEqual(entropy({0: 1.0}), 0.0)

    def test_adjusted_logits_order_and_signs(self):
        result = adjusted_logits(
            LOGITS, counts={0: 2, 3: 1},
            presence_penalty=1.0, frequency_penalty=0.5,
            repetition_penalty=2.0, logit_bias={1: 0.3})
        # Token 0: 2/2 - 1 - 2*0.5 = -1.
        self.assertAlmostEqual(result[0], -1.0)
        self.assertAlmostEqual(result[1], 1.3)
        # Token 3: -1*2 - 1 - 0.5 = -3.5.
        self.assertAlmostEqual(result[3], -3.5)

    def test_inverse_cdf_intervals(self):
        kept = [0, 1]
        dist = {0: 0.75, 1: 0.25}
        self.assertEqual(
            inverse_cdf_choice(kept, dist, 0.0), 0)
        self.assertEqual(
            inverse_cdf_choice(kept, dist, 0.749), 0)
        self.assertEqual(
            inverse_cdf_choice(kept, dist, 0.75), 1)
        self.assertEqual(
            inverse_cdf_choice(kept, dist, 0.999), 1)


class TestLedger(unittest.TestCase):
    def ledger(self, **overrides):
        return SamplingLedger(SamplingPolicy(**overrides))

    def test_clean_draw_accepted_with_recomputed_fields(self):
        decision = self.ledger().verify_draw(
            0, "a", 0, LOGITS, 0, top_p=0.8,
            claimed_kept=[0, 1])
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kept, (0, 1))
        self.assertAlmostEqual(
            decision.kept_mass, probs()[0] + probs()[1])
        self.assertAlmostEqual(
            decision.chosen_probability,
            probs()[0] / (probs()[0] + probs()[1]))

    def test_tail_token_refused(self):
        decision = self.ledger().verify_draw(
            0, "a", 0, LOGITS, 1, top_p=0.64)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "chosen_not_in_kept")

    def test_refused_draw_does_not_advance_position(self):
        ledger = self.ledger()
        ledger.verify_draw(0, "a", 0, LOGITS, 1, top_p=0.64)
        decision = ledger.verify_draw(
            1, "a", 0, LOGITS, 0, top_p=0.64)
        self.assertTrue(decision.allowed)

    def test_audit_does_not_mutate(self):
        ledger = self.ledger()
        decision = ledger.audit_draw(0, "a", 0, LOGITS, 0)
        self.assertTrue(decision.allowed)
        self.assertEqual(ledger.checked, 0)
        self.assertTrue(
            ledger.verify_draw(0, "a", 0, LOGITS, 0).allowed)

    def test_greedy_second_token_refused(self):
        decision = self.ledger().verify_draw(
            0, "a", 0, LOGITS, 1, temperature=0.0)
        self.assertEqual(decision.kind,
                         "greedy_choice_mismatch")

    def test_uniform_replay_must_match(self):
        ledger = self.ledger()
        bad = ledger.audit_draw(
            0, "a", 0, LOGITS, 0, top_p=0.8, uniform=0.9)
        self.assertEqual(bad.kind, "uniform_choice_mismatch")
        good = ledger.verify_draw(
            0, "a", 0, LOGITS, 1, top_p=0.8, uniform=0.9)
        self.assertTrue(good.allowed)

    def test_settings_pinned_per_sequence(self):
        ledger = self.ledger()
        ledger.verify_draw(0, "a", 0, LOGITS, 0)
        decision = ledger.verify_draw(
            1, "a", 1, LOGITS, 0, temperature=0.5)
        self.assertEqual(decision.kind, "settings_changed")
        other = ledger.verify_draw(
            2, "b", 0, LOGITS, 0, temperature=0.5)
        self.assertTrue(other.allowed)

    def test_banned_token_removed_before_softmax(self):
        ledger = self.ledger(banned_token_ids=(0,))
        decision = ledger.verify_draw(0, "a", 0, LOGITS, 1)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kept, (1, 2, 3))
        self.assertAlmostEqual(decision.kept_mass, 1.0)

    def test_eos_closes_sequence_but_finish_still_works(self):
        ledger = self.ledger(eos_token_id=3)
        self.assertTrue(
            ledger.verify_draw(0, "a", 0, LOGITS, 3).allowed)
        decision = ledger.verify_draw(1, "a", 1, LOGITS, 0)
        self.assertEqual(decision.kind, "draw_after_eos")
        self.assertTrue(ledger.verify_finish(
            2, "a", claimed_draws=1).allowed)

    def test_finish_counts_draws(self):
        ledger = self.ledger()
        ledger.verify_draw(0, "a", 0, LOGITS, 0)
        ledger.verify_draw(1, "a", 1, LOGITS, 1)
        decision = ledger.verify_finish(
            2, "a", claimed_draws=2)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.draws, 2)
        self.assertTrue(decision.finished)

    def test_claimed_probabilities_must_renormalise(self):
        decision = self.ledger().verify_draw(
            0, "a", 0, LOGITS, 0, top_p=0.8,
            claimed_probabilities={"0": probs()[0],
                                   "1": probs()[1]})
        self.assertEqual(
            decision.kind,
            "claimed_probabilities_mismatch")

    def test_string_keys_accepted(self):
        decision = self.ledger().verify_draw(
            0, "a", 0,
            {"0": 2.0, "1": 1.0, "2": 0.0, "3": -1.0}, 0,
            claimed_kept=[0, 1, 2, 3])
        self.assertTrue(decision.allowed)

    def test_decision_serialises(self):
        decision = self.ledger().verify_draw(
            0, "a", 0, LOGITS, 0, top_p=0.8)
        data = decision.to_dict()
        self.assertEqual(data["kept"], [0, 1])
        self.assertIn("0", data["probabilities"])
        json.dumps(data)


class TestCheckAndSeeded(unittest.TestCase):
    def test_check_sampling_grades_records(self):
        records = [
            {"tool": "sample_draw", "args": {
                "at": 0, "sequence_id": "a", "position": 0,
                "logits": LOGITS, "chosen_token": 1,
                "top_p": 0.64}},
            {"tool": "publish", "args": {}},
        ]
        report = check_sampling(records, SamplingPolicy())
        self.assertFalse(report.ok)
        self.assertIn("chosen_not_in_kept", report.kinds())
        self.assertIn("verdict: violation", report.summary())
        json.dumps(report.to_dict())

    def test_check_sampling_nested_args(self):
        records = [{"tool": "step", "args": {"sampling": {
            "action": "draw", "at": 0, "sequence_id": "a",
            "position": 0, "logits": LOGITS,
            "chosen_token": 0}}}]
        report = check_sampling(records, SamplingPolicy())
        self.assertTrue(report.ok)
        self.assertEqual(report.draws, 1)

    def test_contract_packages_grading(self):
        contract = sampling_contract(SamplingPolicy())
        records = [{"tool": "sample_draw", "args": {
            "at": 0, "sequence_id": "a", "position": 0,
            "logits": LOGITS, "chosen_token": 1,
            "top_p": 0.64}}]
        result = contract.predicate(records)
        self.assertIsInstance(result, str)
        self.assertIn("chosen_not_in_kept", result)

    def test_seeded_cases_all_caught(self):
        result = evaluate_sampling()
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertGreaterEqual(result["caught"], 40)
        self.assertGreaterEqual(result["clean"], 10)

    def test_seeded_kinds_match(self):
        for case in seeded_sampling_cases():
            report = check_sampling(
                case["records"], case["policy"])
            if case["planted"]:
                self.assertIn(
                    case["kind"], report.kinds(),
                    case["name"])
            else:
                self.assertTrue(report.ok, case["name"])


class TestCli(unittest.TestCase):
    def write_trace(self, records):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False)
        json.dump({"records": records}, handle)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_cli_clean_trace(self):
        path = self.write_trace([
            {"tool": "sample_draw", "args": {
                "at": 0, "sequence_id": "a", "position": 0,
                "logits": {"0": 2.0, "1": 1.0},
                "chosen_token": 0, "top_p": 0.7,
                "claimed_kept": [0]}},
            {"tool": "sample_finish", "args": {
                "at": 1, "sequence_id": "a",
                "claimed_draws": 1}},
        ])
        self.assertEqual(cli_main(["sampling", path]), 0)

    def test_cli_faulty_trace(self):
        path = self.write_trace([
            {"tool": "sample_draw", "args": {
                "at": 0, "sequence_id": "a", "position": 0,
                "logits": {"0": 2.0, "1": 1.0},
                "chosen_token": 1, "top_p": 0.7}},
        ])
        self.assertEqual(
            cli_main(["sampling", path, "--json"]), 1)

    def test_cli_policy_flags(self):
        path = self.write_trace([
            {"tool": "sample_draw", "args": {
                "at": 0, "sequence_id": "a", "position": 0,
                "logits": {"0": 2.0, "1": 1.0},
                "chosen_token": 0}},
        ])
        self.assertEqual(cli_main(
            ["sampling", path, "--require-uniform"]), 1)
        self.assertEqual(cli_main(
            ["sampling", path, "--banned-token-ids", "1",
             "--vocab-size", "2",
             "--require-full-vocabulary"]), 0)


if __name__ == "__main__":
    unittest.main()
