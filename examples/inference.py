"""Inference budget contract example.

A 9,000 token prompt with no prefix cache reuse is refused
before the call runs, because prefill and the estimated KV
footprint both break their caps. The same loop with a reused
prefix plans and settles cleanly, and a recorded trace that
crosses the run prefill cap compiles into a regression case
that replays the bad step in context. The seeded cases then
grade the planted breaks.
"""

from agent_loop_contracts import (
    InferenceBudget,
    InferenceGate,
    ModelShape,
    check_inference_regression,
    compile_inference_regressions,
    evaluate_inference,
)


def main():
    shape = ModelShape(layers=32, kv_heads=8, head_dim=128)
    budget = InferenceBudget(
        max_prefill_tokens_per_step=4000,
        max_output_tokens_per_step=1000,
        max_kv_bytes_per_step=shape.kv_bytes(8000),
        max_latency_ms_per_step=5000,
        max_total_prefill_tokens=10000,
        max_total_latency_ms=20000)
    gate = InferenceGate(budget, shape)

    decision = gate.plan(0, 9000, max_output_tokens=100,
                         latency_budget_ms=900)
    print("uncached 9000 token prompt: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    decision = gate.plan(0, 7000, cached_tokens=6500,
                         max_output_tokens=500,
                         latency_budget_ms=2000)
    print("7000 token prompt, 6500 cached: allowed=%s "
          "prefill=%d context=%d kv estimate=%d bytes"
          % (decision.allowed, decision.prefill_tokens,
             decision.context_tokens, decision.kv_bytes))
    decision = gate.settle(0, 320, latency_ms=1400)
    print("settled: allowed=%s output=%d cache hit rate=%.0f%%"
          % (decision.allowed, decision.output_tokens,
             100 * decision.cache_hit_rate))

    def record(index, prompt, cached):
        return {"index": index, "tool": "model_call",
                "args": {"inference": {
                    "prompt_tokens": prompt,
                    "cached_tokens": cached,
                    "output_tokens": 100,
                    "latency_ms": 900}},
                "status": "accepted"}

    trace = [record(0, 4000, 0), record(1, 4000, 0),
             record(2, 4000, 0)]
    cases = compile_inference_regressions(trace, budget,
                                          shape=shape)
    print("regression cases compiled:", len(cases),
          cases[0]["name"])
    replay = check_inference_regression(cases[0])
    fixed = check_inference_regression(cases[0], usage={
        "prompt_tokens": 4000, "cached_tokens": 3500,
        "output_tokens": 100, "latency_ms": 900})
    print("recorded usage replays ok=%s, cached fix ok=%s"
          % (replay.ok, fixed.ok))
    print("seeded:", evaluate_inference())


if __name__ == "__main__":
    main()
