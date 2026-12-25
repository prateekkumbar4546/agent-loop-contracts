"""agent-loop-contracts: contracts for agent loops.

Grade every step against preconditions, postconditions, and invariants.
Govern the budget before spend happens. Roll back to a verified
checkpoint when a contract fails. Compile failure traces into regression
eval cases. Shrink a failing trace to a 1-minimal counterexample.
Report which contracts a suite actually exercised, and which only
passed vacuously. Grade side effects for exactly-once behaviour and
replay safety. Diff trajectories before shipping a change.

Standard library only. No model calls, no network, no framework lock-in.
"""

from .budget import BudgetDecision, BudgetGovernor, BudgetLimits
from .compiler import (
    EvalCase,
    EvalResult,
    compile_suite,
    compile_trace,
    load_suite,
    run_eval_case,
    run_suite,
    save_suite,
)
from .contracts import (
    Contract,
    TrajectoryContract,
    Violation,
    check_contracts,
    check_trajectory,
    final_state_has,
    invariant,
    matches,
    max_steps,
    monotonic,
    never_tool_after,
    no_repeated_tool,
    non_negative,
    only_changes,
    post,
    pre,
    requires_keys,
    tool_at_most,
    tool_before,
    total_tokens_at_most,
    unchanged,
    value_in,
    value_in_range,
)
from .coverage import (
    ContractCoverage,
    CoverageReport,
    SuiteCoverageReport,
    contract_coverage,
    suite_coverage,
)
from .diff import TrajectoryDiff, diff_trajectories
from .idempotency import (
    EffectFinding,
    EffectLedger,
    effect_fingerprint,
    effect_ledger,
    evaluate_idempotency,
    exactly_once,
    idempotent_effects,
    replay_safety,
    seeded_idempotency_cases,
)
from .minimize import (
    MinimizationResult,
    compile_minimized,
    evaluate_minimizer,
    minimize_counterexample,
)
from .runtime import (
    LoopConfig,
    LoopRunner,
    RunResult,
    StepOutcome,
    StepRecord,
    run_loop,
)

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "BudgetDecision",
    "BudgetGovernor",
    "BudgetLimits",
    "Contract",
    "ContractCoverage",
    "CoverageReport",
    "EffectFinding",
    "EffectLedger",
    "EvalCase",
    "EvalResult",
    "LoopConfig",
    "LoopRunner",
    "MinimizationResult",
    "RunResult",
    "StepOutcome",
    "StepRecord",
    "SuiteCoverageReport",
    "TrajectoryContract",
    "TrajectoryDiff",
    "Violation",
    "check_contracts",
    "check_trajectory",
    "compile_minimized",
    "compile_suite",
    "compile_trace",
    "contract_coverage",
    "diff_trajectories",
    "effect_fingerprint",
    "effect_ledger",
    "evaluate_idempotency",
    "evaluate_minimizer",
    "exactly_once",
    "final_state_has",
    "idempotent_effects",
    "invariant",
    "load_suite",
    "matches",
    "minimize_counterexample",
    "max_steps",
    "monotonic",
    "never_tool_after",
    "no_repeated_tool",
    "non_negative",
    "only_changes",
    "post",
    "pre",
    "replay_safety",
    "requires_keys",
    "run_eval_case",
    "run_loop",
    "run_suite",
    "save_suite",
    "seeded_idempotency_cases",
    "suite_coverage",
    "tool_at_most",
    "tool_before",
    "total_tokens_at_most",
    "unchanged",
    "value_in",
    "value_in_range",
]
