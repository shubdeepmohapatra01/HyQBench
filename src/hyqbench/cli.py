# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Command-line entry point.

::

    hyqbench list
    hyqbench metrics
    hyqbench run cat_state --size 4
    hyqbench run --all --device default.hybrid --csv results.csv
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .core import (
    DEFAULT_DEVICE,
    default_sizes,
    get_benchmark,
    get_benchmark_class,
    iter_instances,
    list_benchmarks,
    run_suite,
)
from .core.metrics import metric_specs
from .core.report import summary_table, to_csv, to_json


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for all subcommands."""
    parser = argparse.ArgumentParser(prog="hyqbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list the registered benchmarks")
    sub.add_parser("metrics", help="list the registered metrics")

    run = sub.add_parser("run", help="run one or more benchmarks")
    run.add_argument("benchmark", nargs="?", help="benchmark name; omit with --all")
    run.add_argument("--size", type=int, action="append", help="size (repeatable)")
    run.add_argument("--all", action="store_true", help="run every benchmark")
    run.add_argument("--device", default=DEFAULT_DEVICE, help="hybridlane device")
    run.add_argument("--cutoff", type=int, help="Fock truncation")
    run.add_argument("--shots", type=int, help="shot count; omit for analytic")
    run.add_argument("--metrics", help="comma-separated metric names")
    run.add_argument("--json", dest="json_path", help="write results as JSON here")
    run.add_argument("--csv", dest="csv_path", help="write results as CSV here")
    return parser


def _cmd_list() -> int:
    """Print the registered benchmarks with their families and sizes."""
    for name in list_benchmarks():
        cls = get_benchmark_class(name)
        sizes = ", ".join(str(s) for s in default_sizes(name)) or "-"
        print(f"{name:<18} {cls.family!s:<20} {cls.size_label}={sizes}")
    return 0


def _cmd_metrics() -> int:
    """Print the registered metrics with what they need and what they mean."""
    for name, spec in metric_specs().items():
        needs = ",".join(sorted(spec.needs)) or "-"
        print(f"{name:<24} needs={needs:<16} {spec.description}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Run the selected benchmarks and emit a table plus any requested files."""
    if args.all:
        instances = list(iter_instances())
    elif args.benchmark:
        sizes = args.size or list(default_sizes(args.benchmark))
        if not sizes:
            print(f"error: {args.benchmark} has no default sizes; pass --size", file=sys.stderr)
            return 2
        instances = [get_benchmark(args.benchmark, s) for s in sizes]
    else:
        print("error: name a benchmark or pass --all", file=sys.stderr)
        return 2

    metrics = tuple(args.metrics.split(",")) if args.metrics else None
    results = run_suite(
        instances,
        device=args.device,
        cutoff=args.cutoff,
        shots=args.shots,
        metrics=metrics,
    )

    print(summary_table(results))
    if args.json_path:
        to_json(results, args.json_path)
        print(f"\nwrote {args.json_path}")
    if args.csv_path:
        to_csv(results, args.csv_path)
        print(f"wrote {args.csv_path}")
    return 0 if all(r.valid for r in results) else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI, returning the process exit status."""
    args = _build_parser().parse_args(argv)
    if args.command == "list":
        return _cmd_list()
    if args.command == "metrics":
        return _cmd_metrics()
    return _cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
