import unittest

from agent_loop_contracts import (
    BeamLedger,
    BeamPolicy,
    beam_contract,
    check_beam,
    evaluate_beam,
    seeded_beam_cases,
)


def policy(**overrides):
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


def parents():
    return [{"tokens": [10], "cum_logprob": -0.2},
            {"tokens": [20], "cum_logprob": -0.5}]


def candidates():
    return [{"parent": 0, "token": 11, "logprob": -0.1},
            {"parent": 0, "token": 12, "logprob": -0.9},
            {"parent": 1, "token": 21, "logprob": -0.1},
            {"parent": 1, "token": 22, "logprob": -0.2}]


def kept():
    return [{"parent": 0, "token": 11, "cum_logprob": -0.3},
            {"parent": 1, "token": 21, "cum_logprob": -0.6}]


def step(gate, **overrides):
    kwargs = {
        "search_id": "search-1",
        "at": 0,
        "parents": parents(),
        "candidates": candidates(),
        "kept": kept(),
        "model_version": "model-v3",
    }
    kwargs.update(overrides)
    return gate.verify_step(**kwargs)


def finish(gate, **overrides):
    kwargs = {
        "search_id": "search-1",
        "at": 0,
        "finished": [
            {"tokens": [10, 2], "cum_logprob": -1.0},
            {"tokens": [20, 21, 22, 2],
             "cum_logprob": -1.6}],
        "selected_index": 1,
        "live": [],
        "model_version": "model-v3",
    }
    kwargs.update(overrides)
    return gate.verify_finish(**kwargs)


def kinds(decision):
    return [f.kind for f in decision.findings]


class PolicyTests(unittest.TestCase):
    def test_policy_round_trip(self):
        pol = policy(min_length=2,
                     no_repeat_ngram_size=3,
                     require_optimal_finish=True)
        self.assertEqual(
            BeamPolicy.from_dict(pol.to_dict()), pol)

    def test_policy_fingerprint_checked(self):
        data = policy().to_dict()
        data["beam_width"] = 4
        with self.assertRaises(ValueError):
            BeamPolicy.from_dict(data)

    def test_policy_unknown_field_rejected(self):
        data = policy().to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            BeamPolicy.from_dict(data)

    def test_beam_width_required(self):
        with self.assertRaises(ValueError):
            BeamPolicy(beam_width=0)

    def test_negative_alpha_rejected(self):
        with self.assertRaises(ValueError):
            policy(length_penalty_alpha=-0.5)

    def test_optimal_finish_needs_max_length(self):
        with self.assertRaises(ValueError):
            BeamPolicy(beam_width=2,
                       require_optimal_finish=True)

    def test_normalised_score_arithmetic(self):
        pol = policy(length_penalty_alpha=1.0)
        self.assertAlmostEqual(
            pol.normalised_score(-1.6, 4), -0.4)
        raw = policy(length_penalty_alpha=0.0)
        self.assertAlmostEqual(
            raw.normalised_score(-1.6, 4), -1.6)

    def test_optimistic_bound_arithmetic(self):
        pol = policy()
        self.assertAlmostEqual(
            pol.optimistic_bound(-0.6), -0.06)


class StepTests(unittest.TestCase):
    def test_faithful_step_accepted(self):
        gate = BeamLedger(policy())
        decision = step(gate)
        self.assertTrue(decision.allowed, decision.message)
        self.assertEqual(decision.kept, 2)
        self.assertEqual(decision.live, 2)
        self.assertAlmostEqual(
            decision.best_kept_score, -0.3)

    def test_worse_beam_kept_refused(self):
        gate = BeamLedger(policy())
        decision = step(gate, kept=[
            kept()[0],
            {"parent": 1, "token": 22,
             "cum_logprob": -0.7}])
        self.assertFalse(decision.allowed)
        self.assertIn("kept_not_top_k", kinds(decision))

    def test_underfilled_beam_refused(self):
        gate = BeamLedger(policy())
        decision = step(gate, kept=[kept()[0]])
        self.assertIn("beam_underfilled", kinds(decision))

    def test_cum_score_recomputed(self):
        gate = BeamLedger(policy())
        decision = step(gate, kept=[
            {"parent": 0, "token": 11,
             "cum_logprob": -0.05}, kept()[1]])
        self.assertIn("cum_logprob_mismatch",
                      kinds(decision))

    def test_positive_logprob_refused(self):
        gate = BeamLedger(policy())
        decision = step(gate, candidates=[
            {"parent": 0, "token": 11, "logprob": 0.1},
        ] + candidates()[1:], kept=[
            {"parent": 0, "token": 11,
             "cum_logprob": -0.1}, kept()[1]])
        self.assertIn("positive_logprob", kinds(decision))

    def test_refusal_mutates_nothing(self):
        gate = BeamLedger(policy())
        step(gate, kept=[kept()[0]])
        self.assertEqual(gate.accepted, 0)
        self.assertEqual(gate.rejected, 1)
        # The same search can still take a faithful step.
        self.assertTrue(step(gate, at=1).allowed)

    def test_audit_mutates_nothing(self):
        gate = BeamLedger(policy())
        decision = gate.audit_step(
            "search-1", 0, parents(), candidates(), kept(),
            model_version="model-v3")
        self.assertTrue(decision.allowed)
        self.assertEqual(gate.checked, 0)
        self.assertTrue(step(gate).allowed)

    def test_second_step_continuity(self):
        gate = BeamLedger(policy())
        self.assertTrue(step(gate).allowed)
        decision = step(
            gate, at=1,
            parents=[{"tokens": [10, 11],
                      "cum_logprob": -0.3},
                     {"tokens": [20, 21],
                      "cum_logprob": -0.6}],
            candidates=[
                {"parent": 0, "token": 13,
                 "logprob": -0.1},
                {"parent": 1, "token": 23,
                 "logprob": -0.1}],
            kept=[{"parent": 0, "token": 13,
                   "cum_logprob": -0.4},
                  {"parent": 1, "token": 23,
                   "cum_logprob": -0.7}])
        self.assertTrue(decision.allowed, decision.message)

    def test_parent_swap_refused(self):
        gate = BeamLedger(policy())
        self.assertTrue(step(gate).allowed)
        decision = step(
            gate, at=1,
            parents=[{"tokens": [10, 11],
                      "cum_logprob": -0.3},
                     {"tokens": [99, 98],
                      "cum_logprob": -0.6}],
            candidates=[
                {"parent": 0, "token": 13,
                 "logprob": -0.1},
                {"parent": 1, "token": 23,
                 "logprob": -0.1}],
            kept=[{"parent": 0, "token": 13,
                   "cum_logprob": -0.4},
                  {"parent": 1, "token": 23,
                   "cum_logprob": -0.7}])
        self.assertIn("parent_continuity_mismatch",
                      kinds(decision))

    def test_eos_selection_moves_to_finished(self):
        gate = BeamLedger(policy())
        decision = step(gate, candidates=[
            {"parent": 0, "token": 2, "logprob": -0.05},
        ] + candidates()[1:], kept=[
            {"parent": 0, "token": 2,
             "cum_logprob": -0.25}, kept()[1]])
        self.assertTrue(decision.allowed, decision.message)
        self.assertEqual(decision.live, 1)
        self.assertEqual(decision.finished, 1)

    def test_step_regression_refused(self):
        gate = BeamLedger(policy())
        self.assertTrue(step(gate, at=3).allowed)
        decision = step(gate, at=2)
        self.assertIn("step_regression", kinds(decision))

    def test_duplicate_step_refused(self):
        gate = BeamLedger(policy())
        self.assertTrue(step(gate).allowed)
        self.assertIn("duplicate_step",
                      kinds(step(gate)))

    def test_tie_break_parent_then_token(self):
        gate = BeamLedger(policy())
        decision = step(gate, candidates=[
            {"parent": 1, "token": 21, "logprob": 0.0},
            {"parent": 0, "token": 12, "logprob": -0.3},
            {"parent": 0, "token": 11, "logprob": -0.3}],
            kept=[
                {"parent": 0, "token": 11,
                 "cum_logprob": -0.5},
                {"parent": 0, "token": 12,
                 "cum_logprob": -0.5}])
        self.assertTrue(decision.allowed, decision.message)


class FinishTests(unittest.TestCase):
    def test_length_penalty_picks_longer(self):
        gate = BeamLedger(policy())
        decision = finish(gate)
        self.assertTrue(decision.allowed, decision.message)
        self.assertAlmostEqual(
            decision.selected_score, -0.4)

    def test_raw_score_picks_shorter(self):
        gate = BeamLedger(
            policy(length_penalty_alpha=0.0))
        self.assertTrue(
            finish(gate, selected_index=0).allowed)

    def test_selected_not_best_refused(self):
        gate = BeamLedger(policy())
        decision = finish(gate, selected_index=0)
        self.assertIn("selected_not_best", kinds(decision))

    def test_premature_finish_refused(self):
        gate = BeamLedger(
            policy(require_optimal_finish=True))
        decision = finish(gate, live=[
            {"tokens": [30, 31], "cum_logprob": -0.6}])
        self.assertIn("premature_finish", kinds(decision))

    def test_optimal_finish_bound_clears(self):
        gate = BeamLedger(
            policy(require_optimal_finish=True))
        decision = finish(gate, live=[
            {"tokens": [30, 31], "cum_logprob": -6.0}])
        self.assertTrue(decision.allowed, decision.message)

    def test_claimed_score_recomputed(self):
        gate = BeamLedger(policy())
        decision = finish(
            gate, claimed_selected_score=-0.1)
        self.assertIn("claimed_score_mismatch",
                      kinds(decision))

    def test_finished_pool_must_match_steps(self):
        gate = BeamLedger(policy())
        step(gate, candidates=[
            {"parent": 0, "token": 2, "logprob": -0.05},
        ] + candidates()[1:], kept=[
            {"parent": 0, "token": 2,
             "cum_logprob": -0.25}, kept()[1]])
        decision = finish(
            gate, at=1,
            finished=[{"tokens": [10, 2],
                       "cum_logprob": -0.25}],
            selected_index=0,
            live=[{"tokens": [20, 21],
                   "cum_logprob": -0.6}])
        self.assertTrue(decision.allowed, decision.message)

    def test_invented_finished_hypothesis_refused(self):
        gate = BeamLedger(policy())
        step(gate, candidates=[
            {"parent": 0, "token": 2, "logprob": -0.05},
        ] + candidates()[1:], kept=[
            {"parent": 0, "token": 2,
             "cum_logprob": -0.25}, kept()[1]])
        decision = finish(
            gate, at=1,
            finished=[{"tokens": [10, 2],
                       "cum_logprob": -0.25},
                      {"tokens": [40, 2],
                       "cum_logprob": -0.3}],
            selected_index=0,
            live=[{"tokens": [20, 21],
                   "cum_logprob": -0.6}])
        self.assertIn("finished_pool_mismatch",
                      kinds(decision))

    def test_search_closed_after_finish(self):
        gate = BeamLedger(policy())
        self.assertTrue(finish(gate).allowed)
        self.assertIn("search_finished",
                      kinds(step(gate, at=1)))


class RecordTests(unittest.TestCase):
    def test_check_beam_records(self):
        records = [{"tool": "beam_step", "args": {
            "search_id": "search-1", "at": 0,
            "parents": parents(),
            "candidates": candidates(),
            "kept": kept(),
            "model_version": "model-v3"}}]
        report = check_beam(records, policy())
        self.assertTrue(report.ok, report.summary())
        self.assertEqual(report.records_accepted, 1)

    def test_check_beam_nested_action(self):
        records = [{"tool": "decode", "args": {"beam": {
            "action": "step", "search_id": "search-1",
            "at": 0, "parents": parents(),
            "candidates": candidates(), "kept": kept(),
            "model_version": "model-v3"}}}]
        self.assertTrue(check_beam(records, policy()).ok)

    def test_invalid_record_named(self):
        records = [{"tool": "beam_step", "args": {
            "search_id": "search-1", "at": 0,
            "parents": "nope", "candidates": [],
            "kept": []}}]
        report = check_beam(records, policy())
        self.assertIn("invalid_beam_record", report.kinds())

    def test_contract_predicate(self):
        contract = beam_contract(policy())
        records = [{"tool": "beam_step", "args": {
            "search_id": "search-1", "at": 0,
            "parents": parents(),
            "candidates": candidates(),
            "kept": [kept()[0]],
            "model_version": "model-v3"}}]
        verdict = contract.predicate(records)
        self.assertIn("beam_underfilled", verdict)

    def test_seeded_cases_all_caught(self):
        result = evaluate_beam()
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["caught"], 21)
        self.assertEqual(result["clean"], 8)

    def test_seeded_kinds_match(self):
        for entry in seeded_beam_cases():
            report = check_beam(
                entry["records"], entry["policy"])
            if entry["planted"]:
                self.assertIn(entry["kind"],
                              report.kinds(),
                              entry["name"])
            else:
                self.assertTrue(report.ok, entry["name"])


if __name__ == "__main__":
    unittest.main()
