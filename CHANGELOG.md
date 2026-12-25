# Changelog

## 0.2.0, 2026-12-24

Counterexample minimisation.

- `minimize_counterexample` shrinks a failing trace to a verified
  1-minimal reproducer: delta debugging style step removal, then
  state key removal and value simplification on the violating step.
- Reproduction requires the same failure signature (contract, phase,
  message template with numbers normalised), so deleting the failing
  key does not count as reproducing the original bug.
- `compile_minimized` turns the shrunk trace into one small
  regression eval case. `evaluate_minimizer` reports totals over
  labelled cases and counts failures instead of dropping them.
- Minimisation grades recorded states and never re-runs the step
  function, so it is deterministic and repeats no side effects.
- 25 new tests, 129 total.

## 0.1.0, 2026-12-24

First release.

- Step contracts: preconditions, postconditions, invariants, with
  fail-closed predicates and warn severity.
- Trajectory contracts: tool ordering, repetition limits, per-tool caps,
  monotonic progress, final state, token totals.
- Budget governor: steps, tokens, cost, wall time, and per-tool caps,
  with allow, warn, and deny decisions made before charging.
- Verified rollback to the last checkpoint that passed, plus an optional
  repair callback whose output must pass the contracts to be accepted.
- Eval compiler: failure traces become regression eval cases and JSON
  suites.
- Trajectory diff: first divergence, tool changes, state changes, budget
  deltas, violation deltas, similarity.
- CLI with demo, bench, compile, and diff commands.
- Seeded fault benchmark: 10 faulty scenarios, 4 clean scenarios,
  deterministic and synthetic.
- 104 unit tests, standard library only.
