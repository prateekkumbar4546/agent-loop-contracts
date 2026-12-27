"""Circuit breaker contract example.

A payments dependency fails three times in a row and the breaker
opens. The next call is refused before it runs, a probe after the
cooldown fails and reopens the breaker with the cooldown doubled,
and a later probe succeeds and closes it. The seeded cases then
grade the planted breaks.
"""

from agent_loop_contracts import CircuitBreaker, evaluate_breakers


def failing():
    raise RuntimeError("payments down")


def main():
    breaker = CircuitBreaker("payments")
    for step in range(3):
        decision = breaker.call(step, apply=failing)
        print("call at step %d: allowed=%s [%s]"
              % (step, decision.allowed, decision.kind))

    ran = []
    refused = breaker.call(3, apply=lambda: ran.append(1))
    print("call at step 3: allowed=%s [%s] retry at step %d, "
          "callable ran: %s"
          % (refused.allowed, refused.kind, refused.retry_step,
             bool(ran)))

    probe = breaker.call(7, apply=failing)
    print("probe at step 7: allowed=%s [%s] retry at step %d"
          % (probe.allowed, probe.kind, probe.retry_step))
    early = breaker.call(16, apply=lambda: "receipt")
    print("call at step 16: allowed=%s [%s]"
          % (early.allowed, early.kind))
    recovered = breaker.call(17, apply=lambda: "receipt")
    print("probe at step 17: allowed=%s [%s] result=%s"
          % (recovered.allowed, recovered.kind, recovered.result))
    print("state:", breaker.state)
    print("seeded:", evaluate_breakers())


if __name__ == "__main__":
    main()
