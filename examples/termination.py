"""Termination certificate example.

A queue-draining loop carries a certificate over ``items_left``.
The clean run decreases it to the floor. The faulty run retries
without draining, so the measure holds equal with no grace left
and the certificate names the step that broke the proof.
"""

from agent_loop_contracts import check_termination, issue_certificate


def main():
    cert = issue_certificate({"items_left": 3}, ["items_left"])
    print("certificate:", cert.to_dict())
    clean = [{"items_left": n} for n in (3, 2, 1, 0)]
    print("clean:", check_termination(clean, cert).to_dict()["verdict"])
    faulty = [{"items_left": n} for n in (3, 2, 2, 2)]
    report = check_termination(faulty, cert)
    print("faulty:", report.verdict)
    for finding in report.findings:
        print(" ", finding.kind, finding.message)


if __name__ == "__main__":
    main()
