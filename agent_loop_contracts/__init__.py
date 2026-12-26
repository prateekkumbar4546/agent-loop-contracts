"""agent-loop-contracts: contracts for agent loops.

Grade every step against preconditions, postconditions, and invariants.
Govern the budget before spend happens. Roll back to a verified
checkpoint when a contract fails. Compile failure traces into regression
eval cases. Shrink a failing trace to a 1-minimal counterexample.
Report which contracts a suite actually exercised, and which only
passed vacuously. Grade side effects for exactly-once behaviour and
replay safety. Fuzz seed states and trajectories against a
forbidden-state oracle to find contract gaps. Hold liveness
deadlines pending until their bound passes, then fail the step
that confirms the miss. Diff trajectories before shipping a change.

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
from .deadline import (
    Deadline,
    DeadlineFinding,
    DeadlineReport,
    check_deadlines,
    evaluate_deadlines,
    responds_within,
    seeded_deadline_cases,
    state_within,
    tool_by_tokens,
    tool_within,
)
from .diff import TrajectoryDiff, diff_trajectories
from .fuzz import (
    FuzzFinding,
    FuzzReport,
    evaluate_fuzzer,
    fuzz_contracts,
    fuzz_trajectory,
    mutate_records,
    mutate_state,
    seeded_fuzz_cases,
)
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
from .stall import (
    StallFinding,
    StallReport,
    detect_stalls,
    evaluate_stall_detector,
    no_state_cycle,
    no_tool_cycle,
    seeded_stall_cases,
    state_fingerprint,
)
from .runtime import (
    LoopConfig,
    LoopRunner,
    RunResult,
    StepOutcome,
    StepRecord,
    run_loop,
)

__version__ = "0.7.0"

__all__ = [
    "__version__",
    "BudgetDecision",
    "BudgetGovernor",
    "BudgetLimits",
    "Contract",
    "ContractCoverage",
    "Deadline",
    "DeadlineFinding",
    "DeadlineReport",
    "CoverageReport",
    "EffectFinding",
    "EffectLedger",
    "EvalCase",
    "EvalResult",
    "FuzzFinding",
    "FuzzReport",
    "LoopConfig",
    "LoopRunner",
    "MinimizationResult",
    "RunResult",
    "StepOutcome",
    "StallFinding",
    "StallReport",
    "StepRecord",
    "SuiteCoverageReport",
    "TrajectoryContract",
    "TrajectoryDiff",
    "Violation",
    "check_contracts",
    "check_deadlines",
    "check_trajectory",
    "compile_minimized",
    "compile_suite",
    "compile_trace",
    "contract_coverage",
    "detect_stalls",
    "diff_trajectories",
    "effect_fingerprint",
    "effect_ledger",
    "evaluate_deadlines",
    "evaluate_fuzzer",
    "evaluate_idempotency",
    "evaluate_minimizer",
    "evaluate_stall_detector",
    "exactly_once",
    "final_state_has",
    "fuzz_contracts",
    "fuzz_trajectory",
    "idempotent_effects",
    "invariant",
    "load_suite",
    "matches",
    "mutate_records",
    "mutate_state",
    "minimize_counterexample",
    "max_steps",
    "monotonic",
    "never_tool_after",
    "no_state_cycle",
    "no_tool_cycle",
    "no_repeated_tool",
    "non_negative",
    "only_changes",
    "post",
    "pre",
    "replay_safety",
    "requires_keys",
    "responds_within",
    "run_eval_case",
    "run_loop",
    "run_suite",
    "save_suite",
    "state_fingerprint",
    "state_within",
    "seeded_deadline_cases",
    "seeded_fuzz_cases",
    "seeded_idempotency_cases",
    "seeded_stall_cases",
    "suite_coverage",
    "tool_at_most",
    "tool_before",
    "tool_by_tokens",
    "tool_within",
    "total_tokens_at_most",
    "unchanged",
    "value_in",
    "value_in_range",
]
