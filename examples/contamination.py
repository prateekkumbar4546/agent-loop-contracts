"""Eval contamination contract example.

One eval item is registered with its answer and the suite
is frozen. A clean training item is admitted. A long
training document that embeds the eval item verbatim is
refused on containment even though its Jaccard similarity
stays inside the bound, and a training item carrying only
the answer is refused as an answer leak. The seeded cases
then grade the planted breaks.
"""

from agent_loop_contracts import (
    ContaminationLedger,
    ContaminationPolicy,
    evaluate_contamination,
)

EVAL = ("a train leaves the station at dawn and travels "
        "toward the river crossing near the old mill")
CLEAN = ("photosynthesis converts sunlight water and carbon "
         "dioxide into oxygen and stored chemical energy")


def main():
    ledger = ContaminationLedger(ContaminationPolicy(
        max_jaccard=0.5, max_containment=0.8, shingle_size=3))
    ledger.register_eval(
        "eval-1", 0, EVAL,
        answer="forty two kilometres per hour")
    ledger.freeze_eval_suite(1, "suite-1")

    clean = ledger.admit_training("train-1", 2, CLEAN)
    print("clean item: allowed=%s [%s] closest Jaccard %g"
          % (clean.allowed, clean.kind, clean.jaccard))

    embedded = ledger.admit_training(
        "train-2", 3, CLEAN + " " + EVAL + " " + CLEAN)
    print("embedded eval item: allowed=%s [%s] Jaccard %g "
          "containment %g"
          % (embedded.allowed, embedded.kind,
             embedded.jaccard, embedded.containment))

    answer = ledger.admit_training(
        "train-3", 4,
        "the worked solution ends with forty two "
        "kilometres per hour exactly")
    print("answer only: allowed=%s [%s] matched %s"
          % (answer.allowed, answer.kind, answer.matched_id))

    sealed = ledger.seal_dataset(
        5, claimed_checked=3, claimed_admitted=1,
        claimed_rejected=2)
    print("seal with matching claims: allowed=%s [%s]"
          % (sealed.allowed, sealed.kind))
    print("seeded:", evaluate_contamination())


if __name__ == "__main__":
    main()
