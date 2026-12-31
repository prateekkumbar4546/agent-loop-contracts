"""Beam search contract example.

A decoding step records two parents, three candidate
expansions, and the beams it kept. Keeping the beam
scoring -0.7 over the recorded expansion scoring -0.6
is refused by name, a faithful top two is accepted, and
a finish declared while a live beam could still beat
the length normalised winner is refused as premature.
The seeded cases then grade the planted breaks.
"""

from agent_loop_contracts import (
    BeamLedger,
    BeamPolicy,
    evaluate_beam,
)


def build():
    return BeamLedger(BeamPolicy(
        beam_width=2,
        length_penalty_alpha=1.0,
        eos_token=2,
        vocab_size=1000,
        max_length=10,
        model_version="model-v3",
        require_optimal_finish=True))


def main():
    ledger = build()
    parents = [{"tokens": [10], "cum_logprob": -0.2},
               {"tokens": [20], "cum_logprob": -0.5}]
    candidates = [
        {"parent": 0, "token": 11, "logprob": -0.1},
        {"parent": 1, "token": 21, "logprob": -0.1},
        {"parent": 1, "token": 22, "logprob": -0.2}]
    common = {"parents": parents,
              "candidates": candidates,
              "model_version": "model-v3"}

    decision = ledger.verify_step(
        "search-1", 0, kept=[
            {"parent": 0, "token": 11,
             "cum_logprob": -0.3},
            {"parent": 1, "token": 22,
             "cum_logprob": -0.7}], **common)
    print("worse beam kept: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    decision = ledger.verify_step(
        "search-1", 1, kept=[
            {"parent": 0, "token": 11,
             "cum_logprob": -0.3},
            {"parent": 1, "token": 21,
             "cum_logprob": -0.6}], **common)
    print("top beams kept: allowed=%s [%s] kept %d of %d"
          % (decision.allowed, decision.kind,
             decision.kept, decision.candidates))

    decision = ledger.verify_finish(
        "search-2", 2,
        finished=[{"tokens": [10, 2],
                   "cum_logprob": -1.0},
                  {"tokens": [20, 21, 22, 2],
                   "cum_logprob": -1.6}],
        selected_index=1,
        live=[{"tokens": [30, 31],
               "cum_logprob": -0.6}],
        model_version="model-v3")
    print("premature finish: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    decision = ledger.verify_finish(
        "search-2", 3,
        finished=[{"tokens": [10, 2],
                   "cum_logprob": -1.0},
                  {"tokens": [20, 21, 22, 2],
                   "cum_logprob": -1.6}],
        selected_index=1,
        live=[{"tokens": [30, 31],
               "cum_logprob": -6.0}],
        model_version="model-v3")
    print("proved finish: allowed=%s [%s] selected "
          "score %.2f" % (decision.allowed, decision.kind,
                          decision.selected_score))

    result = evaluate_beam()
    print("seeded cases: caught %d, missed %d, false "
          "positives %d on %d clean"
          % (result["caught"], result["missed"],
             result["false_positives"], result["clean"]))


if __name__ == "__main__":
    main()
