import unittest

from agent_loop_contracts import (
    TerminationCertificate,
    check_termination,
    evaluate_termination,
    issue_certificate,
    seeded_termination_cases,
    termination_contract,
)


def states(values, key="left"):
    return [{key: v} for v in values]


class TerminationTests(unittest.TestCase):
    def test_clean_countdown_terminates(self):
        cert = issue_certificate({"left": 3}, ["left"])
        report = check_termination(states([3, 2, 1, 0]), cert)
        self.assertEqual(report.verdict, "terminated")
        self.assertTrue(report.ok)
        self.assertEqual(report.bound_steps, 3)

    def test_progressing_not_terminated(self):
        cert = issue_certificate({"left": 5}, ["left"])
        report = check_termination(states([5, 4]), cert)
        self.assertEqual(report.verdict, "progressing")

    def test_equal_step_violates_without_grace(self):
        cert = issue_certificate({"left": 3}, ["left"])
        report = check_termination(states([3, 3]), cert)
        self.assertEqual(report.verdict, "violated")
        self.assertEqual(report.findings[0].kind, "no_progress")
        self.assertEqual(report.findings[0].step_index, 1)

    def test_grace_allows_poll_but_not_growth(self):
        cert = issue_certificate({"left": 2}, ["left"], grace_steps=1)
        self.assertTrue(check_termination(states([2, 2, 1, 0]), cert).ok)
        bad = check_termination(states([2, 3]), cert)
        self.assertEqual(bad.findings[0].kind, "measure_grew")

    def test_grace_exhausted(self):
        cert = issue_certificate({"left": 3}, ["left"], grace_steps=1)
        report = check_termination(states([3, 3, 3]), cert)
        self.assertFalse(report.ok)
        self.assertEqual(report.grace_used, 2)

    def test_below_floor_named(self):
        cert = issue_certificate({"left": 1}, ["left"])
        report = check_termination(states([1, -1]), cert)
        self.assertIn("below_floor", [f.kind for f in report.findings])

    def test_missing_and_non_numeric_and_bool(self):
        cert = issue_certificate({"left": 2}, ["left"])
        for bad_state in [{}, {"left": "two"}, {"left": True},
                          {"left": float("nan")}, {"left": float("inf")}]:
            report = check_termination([{"left": 2}, bad_state], cert)
            self.assertFalse(report.ok, bad_state)

    def test_initial_mismatch(self):
        cert = issue_certificate({"left": 3}, ["left"])
        report = check_termination(states([2, 1, 0]), cert)
        self.assertIn("initial_mismatch", [f.kind for f in report.findings])

    def test_lexicographic_decrease_allows_later_growth(self):
        cert = issue_certificate({"phase": 2, "left": 0}, ["phase", "left"])
        good = [{"phase": 2, "left": 0}, {"phase": 1, "left": 9},
                {"phase": 0, "left": 0}]
        self.assertEqual(check_termination(good, cert).verdict, "terminated")
        self.assertIsNone(cert.bound_steps)

    def test_lexicographic_growth_violates(self):
        cert = issue_certificate({"phase": 2, "left": 0}, ["phase", "left"])
        bad = [{"phase": 2, "left": 0}, {"phase": 2, "left": 1}]
        self.assertFalse(check_termination(bad, cert).ok)

    def test_float_measure_has_no_bound(self):
        cert = issue_certificate({"loss": 1.5}, ["loss"])
        self.assertIsNone(cert.bound_steps)
        report = check_termination(states([1.5, 1.0, 0.0], "loss"), cert)
        self.assertEqual(report.verdict, "terminated")

    def test_certificate_round_trip_and_tamper(self):
        cert = issue_certificate({"left": 4}, ["left"], grace_steps=2)
        data = cert.to_dict()
        self.assertEqual(TerminationCertificate.from_dict(data), cert)
        data["initial"] = [99]
        with self.assertRaises(ValueError):
            TerminationCertificate.from_dict(data)
        data = cert.to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            TerminationCertificate.from_dict(data)

    def test_issue_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            issue_certificate({}, ["left"])
        with self.assertRaises(ValueError):
            issue_certificate({"left": -1}, ["left"])
        with self.assertRaises(ValueError):
            TerminationCertificate(keys=(), floors=(), initial=())
        with self.assertRaises(ValueError):
            TerminationCertificate(keys=("a", "a"), floors=(0, 0), initial=(1, 1))

    def test_records_input_skips_unaccepted(self):
        cert = issue_certificate({"left": 2}, ["left"])
        records = [
            {"tool": "work", "status": "accepted", "state_after": {"left": 2}},
            {"tool": "work", "status": "denied", "state_after": {"left": 9}},
            {"tool": "work", "status": "accepted", "state_after": {"left": 1}},
            {"tool": "work", "status": "accepted", "state_after": {"left": 0}},
        ]
        self.assertTrue(check_termination(records, cert).ok)

    def test_empty_violates(self):
        cert = issue_certificate({"left": 1}, ["left"])
        self.assertFalse(check_termination([], cert).ok)

    def test_trajectory_contract(self):
        cert = issue_certificate({"left": 2}, ["left"])
        contract = termination_contract(cert)
        good = [{"status": "accepted", "state_after": {"left": 1}}]
        bad = [{"status": "accepted", "state_after": {"left": 2}}]
        self.assertIsNone(contract.check(good))
        self.assertIsNotNone(contract.check(bad))

    def test_seeded_cases_all_caught_no_false_positives(self):
        result = evaluate_termination(seeded_termination_cases())
        self.assertEqual(result["caught"], 5)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 4)

    def test_report_serialises(self):
        cert = issue_certificate({"left": 1}, ["left"])
        data = check_termination(states([1, 0]), cert).to_dict()
        self.assertEqual(data["verdict"], "terminated")
        self.assertEqual(data["measures"], [[1], [0]])


if __name__ == "__main__":
    unittest.main()
