"""Command line interface.

Commands:
  demo     run small contracted loops, then report contract coverage
  bench    run the seeded fault benchmark
  compile  compile a trace JSON file into a regression eval suite
  diff     diff two trace JSON files
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .benchmark import format_benchmark, run_benchmark
from .budget import BudgetLimits
from .compiler import compile_suite, save_suite
from .contracts import invariant, non_negative, post, tool_before, unchanged
from .coverage import contract_coverage
from .diff import diff_trajectories
from .runtime import LoopConfig, LoopRunner, StepOutcome


def _demo() -> int:
    print("Demo 1: a refund agent breaks an invariant and rolls back")
    print("-" * 60)

    def greedy_refund(state, i):
        state["balance"] -= 150
        state["refunded"] = True
        return StepOutcome(state, tool="refund", tokens=120, done=True)

    config = LoopConfig(
        contracts=[non_negative("balance")],
        budget=BudgetLimits(max_tokens=1000, max_cost_usd=1.0),
    )
    result = LoopRunner(config).run(
        greedy_refund, {"balance": 100, "refunded": False}
    )
    print(result.summary())
    print()
    first_result = result

    print("Demo 2: the same failure, with a repair the harness verifies")
    print("-" * 60)

    def repair(checkpoint, violations):
        fixed = dict(checkpoint)
        fixed["balance"] = checkpoint["balance"] - 40
        fixed["refunded"] = True
        fixed["repair_note"] = "capped refund at available balance"
        return fixed

    config = LoopConfig(
        contracts=[non_negative("balance")],
        on_violation="repair_or_rollback",
        repair=repair,
    )
    result = LoopRunner(config).run(
        greedy_refund, {"balance": 100, "refunded": False}
    )
    print(result.summary())
    print()

    print("Demo 3: ship before pay, caught by a trajectory contract")
    print("-" * 60)

    def ship_first(state, i):
        state["shipped"] = True
        return StepOutcome(state, tool="ship", done=True)

    config = LoopConfig(trajectory_contracts=[tool_before("pay", "ship")])
    result = LoopRunner(config).run(ship_first, {"paid": False, "shipped": False})
    print(result.summary())
    print()

    print("Demo 4: which contracts did the first run actually exercise?")
    print("-" * 60)
    report = contract_coverage(
        [non_negative("balance"), unchanged("account_id")],
        [first_result],
        [tool_before("pay", "ship")],
    )
    print(report.summary())
    print()
    print("unchanged(account_id) is vacuous: no state carries that key,")
    print("so the rule had nothing to guard. tool_before(pay,ship) is")
    print("vacuous too: neither tool ran. A contract that never fires")
    print("is not evidence of safety. See examples/coverage.py.")
    print()
    print("Compile any of these traces into regression evals with:")
    print("  agent-loop-contracts compile trace.json --out suite.json")
    return 0


def _bench(as_json: bool) -> int:
    report = run_benchmark()
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_benchmark(report))
    return 0


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _compile(trace_path: str, out_path) -> int:
    trace = _load_json(trace_path)
    suite = compile_suite(trace)
    if out_path:
        save_suite(suite, out_path)
        print("wrote %d case(s) to %s" % (len(suite["cases"]), out_path))
    else:
        print(json.dumps(suite, indent=2, sort_keys=True))
    return 0


def _diff(path_a: str, path_b: str, as_json: bool) -> int:
    result = diff_trajectories(_load_json(path_a), _load_json(path_b))
    if as_json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        print(result.summary())
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-loop-contracts",
        description="Contracts for agent loops: grade every step, roll back "
        "verified checkpoints, govern budget, compile failures into evals.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("demo", help="run the built-in demo")
    bench = sub.add_parser("bench", help="run the seeded fault benchmark")
    bench.add_argument("--json", action="store_true", help="print JSON")

    compile_parser = sub.add_parser(
        "compile", help="compile a trace JSON file into a regression eval suite"
    )
    compile_parser.add_argument("trace", help="path to a trace JSON file")
    compile_parser.add_argument("--out", help="write the suite to this path")

    diff_parser = sub.add_parser("diff", help="diff two trace JSON files")
    diff_parser.add_argument("trace_a")
    diff_parser.add_argument("trace_b")
    diff_parser.add_argument("--json", action="store_true", help="print JSON")

    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            return _demo()
        if args.command == "bench":
            return _bench(args.json)
        if args.command == "compile":
            return _compile(args.trace, args.out)
        if args.command == "diff":
            return _diff(args.trace_a, args.trace_b, args.json)
    except (OSError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
