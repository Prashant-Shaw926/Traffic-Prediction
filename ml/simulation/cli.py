"""Command-line entry for one historical traffic-network simulation.

The simulate command calls run_simulation(). It does not retrain a model and
it does not recompute relationships itself.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

from backend.utils.responses import ApiError
from ml.simulation.config import default_config
from ml.simulation.data_provider import SimulationInputError, load_historical_traffic
from ml.simulation.batch import ExperimentDirectoryError, format_batch_summary, run_batch
from ml.simulation.export import SimulationExport, default_run_directory, export_simulation
from ml.simulation.models import TrafficNetworkSimulation
from ml.simulation.simulation_engine import run_simulation

EXIT_OK = 0
EXIT_UNEXPECTED = 1
EXIT_INPUT = 2
EXIT_ARTIFACT = 3
EXIT_PREDICTION = 4


def _display_time(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")


def _cell(value: object, digits: int = 4) -> str:
    if value is None or isinstance(value, bool):
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    lines = [
        "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)),
        "  ".join("-" * widths[index] for index in range(len(headers))),
    ]
    for row in rows:
        lines.append("  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)))
    return "\n".join(lines)


def _observed_dataset_range() -> str:
    history = load_historical_traffic()
    if history.empty:
        return "unavailable"
    start = pd.Timestamp(history["DateTime"].min())
    end = pd.Timestamp(history["DateTime"].max())
    return f"{_display_time(start)} to {_display_time(end)}"


def validation_problems(result: TrafficNetworkSimulation) -> list[str]:
    """Checks that the printed simulation used the supported junctions and finite predictions."""
    problems: list[str] = []
    if not result.metadata.historical_simulation:
        problems.append("historical_simulation is false.")
    expected = default_config().supported_junctions
    actual = tuple(state.junction_id for state in result.junctions)
    if actual != expected:
        problems.append(
            "junctions are "
            + ", ".join(str(item) for item in actual)
            + "; expected "
            + ", ".join(str(item) for item in expected)
            + "."
        )
    for state in result.junctions:
        try:
            finite = math.isfinite(float(state.predicted_traffic))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            problems.append(
                f"predicted traffic for junction {state.junction_id} is not finite."
            )
    return problems


def format_report(result: TrafficNetworkSimulation) -> str:
    """Readable terminal report for one simulation result."""
    metadata = result.metadata
    lines = [
        "Simulation information",
        f"  Requested timestamp: {_display_time(result.timestamp)}",
        f"  Observed dataset range: {_observed_dataset_range()}",
        (
            "  Simulation window: "
            f"{_display_time(metadata.window_start)} to {_display_time(metadata.window_end)}"
        ),
        f"  Configured dataset end: {metadata.dataset_end}",
        f"  Model: {metadata.model}",
        f"  Features: {metadata.features}",
        f"  Lookback: {metadata.lookback}",
        f"  Relationship discovery: {metadata.relationship_method}",
        "  Supported lags: " + ", ".join(str(lag) for lag in metadata.supported_lags),
        f"  Influence score: {metadata.influence_score_kind}",
        "",
        "Junction results",
        _table(
            (
                "Junction",
                "Predicted Traffic",
                "Historical Traffic",
                "Incoming Influence",
                "Valid Sources",
            ),
            tuple(
                (
                    str(state.junction_id),
                    _cell(state.predicted_traffic),
                    _cell(state.historical_traffic),
                    _cell(state.incoming_influence),
                    str(state.valid_source_count),
                )
                for state in result.junctions
            ),
        ),
        "",
        "Relationship results",
        "  Relationship strength is the absolute Pearson correlation.",
        "  These rows are lagged statistical associations, not physical roads.",
    ]
    if result.relationships:
        lines.append(
            _table(
                (
                    "Source",
                    "Target",
                    "Correlation",
                    "Selected Lag",
                    "Relationship Strength",
                ),
                tuple(
                    (
                        str(item.source_junction),
                        str(item.target_junction),
                        _cell(item.correlation),
                        str(item.lag_hours),
                        _cell(item.absolute_correlation),
                    )
                    for item in result.relationships
                ),
            )
        )
    else:
        lines.append("  No directed relationships were discovered for this window.")
    problems = validation_problems(result)
    finite = not any("not finite" in problem for problem in problems)
    lines.extend(
        [
            "",
            "Validation",
            f"  historical_simulation: {'yes' if metadata.historical_simulation else 'no'}",
            "  junctions: " + ", ".join(str(state.junction_id) for state in result.junctions),
            f"  finite_predictions: {'yes' if finite else 'no'}",
            f"  status: {'failed' if problems else 'ok'}",
        ]
    )
    for problem in problems:
        lines.append(f"  - {problem}")
    return "\n".join(lines)


def _export_plan(
    args: argparse.Namespace,
    result: TrafficNetworkSimulation,
) -> tuple[Path, bool, bool, bool] | None:
    explicit_json = bool(args.export_json)
    explicit_csv = bool(args.export_csv)
    has_directory = args.output_dir is not None
    if not has_directory and not explicit_json and not explicit_csv:
        return None
    if has_directory:
        directory = Path(args.output_dir)
    else:
        directory = default_run_directory(result.timestamp)
    if has_directory and not explicit_json and not explicit_csv:
        return directory, True, True, not bool(args.no_plots)
    return directory, explicit_json, explicit_csv, False


def _print_exports(exported: SimulationExport) -> None:
    print("")
    print("Exports")
    print(f"  directory: {exported.directory}")
    if exported.simulation_json is not None:
        print(f"  json: {exported.simulation_json}")
    if exported.junction_summary_csv is not None:
        print(f"  junctions: {exported.junction_summary_csv}")
    if exported.relationships_csv is not None:
        print(f"  relationships: {exported.relationships_csv}")
    if exported.plot_directory is not None:
        print(f"  plots: {exported.plot_directory}")
    if exported.plot_notes:
        print("Plot notes")
        for note in exported.plot_notes:
            print(f"  {note}")


def run_simulate(args: argparse.Namespace) -> int:
    try:
        result = run_simulation(args.datetime)
    except SimulationInputError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_INPUT
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ARTIFACT
    except (ApiError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_PREDICTION
    except Exception as exc:
        print(f"Simulation failed: {exc}", file=sys.stderr)
        return EXIT_UNEXPECTED

    print(format_report(result))
    plan = _export_plan(args, result)
    if plan is not None:
        directory, write_json, write_csv, write_plots = plan
        try:
            exported = export_simulation(
                result,
                directory,
                write_json=write_json,
                write_csv=write_csv,
                write_plots=write_plots,
            )
        except OSError as exc:
            print(f"Export failed: {exc}", file=sys.stderr)
            return EXIT_UNEXPECTED
        _print_exports(exported)
    if validation_problems(result):
        return EXIT_UNEXPECTED
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ml.simulation.cli",
        description="Run historical traffic-network simulations.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser(
        "simulate",
        help="Run the existing simulation engine for one timestamp.",
    )
    simulate.add_argument("--datetime", required=True, help="Hour-aligned timestamp.")
    simulate.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Run folder for JSON, CSV, and plots. Without --export-json or --export-csv, all three are written.",
    )
    simulate.add_argument(
        "--export-json",
        action="store_true",
        help="Write simulation.json. Uses --output-dir or the default run folder.",
    )
    simulate.add_argument(
        "--export-csv",
        action="store_true",
        help="Write junction and relationship CSV files. Uses --output-dir or the default run folder.",
    )
    simulate.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip figures when --output-dir is set without --export-json or --export-csv.",
    )
    batch = commands.add_parser(
        "batch",
        help="Run the existing simulation engine for several timestamps.",
    )
    batch.add_argument(
        "--datetimes",
        nargs="+",
        required=True,
        help="Hour-aligned timestamps. Each one is simulated independently.",
    )
    batch.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="New experiment folder. An existing directory is refused.",
    )
    return parser


def run_batch_command(args: argparse.Namespace) -> int:
    try:
        outcome = run_batch(list(args.datetimes), args.output_dir)
    except ExperimentDirectoryError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_UNEXPECTED
    print(format_batch_summary(outcome))
    if not outcome.ok:
        return EXIT_UNEXPECTED
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "simulate":
        return run_simulate(args)
    if args.command == "batch":
        return run_batch_command(args)
    print(f"Unknown command: {args.command}", file=sys.stderr)
    return EXIT_UNEXPECTED


if __name__ == "__main__":
    raise SystemExit(main())
