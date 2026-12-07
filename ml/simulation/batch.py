"""Run run_simulation once per timestamp and keep each success in its own folder.

This module does not reimplement relationship discovery, influence, or inference.
An existing experiment directory is left untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from backend.utils.responses import ApiError
from ml.simulation.data_provider import SimulationInputError, parse_simulation_timestamp
from ml.simulation.experiment_export import (
    TimestampStatus,
    write_experiment_report,
    write_experiment_tables,
)
from ml.simulation.experiment_plots import save_experiment_plots
from ml.simulation.export import export_simulation, repo_root
from ml.simulation.models import TrafficNetworkSimulation
from ml.simulation.simulation_engine import run_simulation


class ExperimentDirectoryError(FileExistsError):
    """The requested experiment directory already exists."""


@dataclass(frozen=True)
class BatchOutcome:
    directory: Path
    statuses: tuple[TimestampStatus, ...]
    plot_notes: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return bool(self.statuses) and all(item.status == "success" for item in self.statuses)


def default_batch_directory(moment: datetime | None = None) -> Path:
    """Return results/simulation_experiments/batch_YYYYMMDD_HHMMSS."""
    stamp = moment if moment is not None else datetime.now()
    folder = stamp.strftime("batch_%Y%m%d_%H%M%S")
    return repo_root() / "results" / "simulation_experiments" / folder


def _run_one(
    raw: str,
    runs_root: Path,
    seen: set[str],
    results: list[TrafficNetworkSimulation],
) -> TimestampStatus:
    try:
        stamp = parse_simulation_timestamp(raw)
    except SimulationInputError as exc:
        return TimestampStatus(raw, "failed", str(exc), None)
    key = pd_key(stamp)
    relative = f"runs/{key}"
    if key in seen:
        return TimestampStatus(
            raw,
            "failed",
            "Duplicate timestamp; the earlier attempt was kept.",
            relative if (runs_root / key).exists() else None,
        )
    seen.add(key)
    try:
        result = run_simulation(raw)
    except SimulationInputError as exc:
        return TimestampStatus(raw, "failed", str(exc), None)
    except FileNotFoundError as exc:
        return TimestampStatus(raw, "failed", str(exc), None)
    except (ApiError, RuntimeError) as exc:
        return TimestampStatus(raw, "failed", str(exc), None)
    except Exception as exc:
        return TimestampStatus(raw, "failed", f"Simulation failed: {exc}", None)
    run_dir = runs_root / key
    try:
        export_simulation(result, run_dir)
    except OSError as exc:
        return TimestampStatus(raw, "failed", f"Export failed: {exc}", relative)
    results.append(result)
    return TimestampStatus(raw, "success", "", relative)


def pd_key(stamp: object) -> str:
    return pd.Timestamp(stamp).strftime("%Y-%m-%d_%H-%M")


def format_batch_summary(outcome: BatchOutcome) -> str:
    """Readable terminal summary for one batch."""
    successes = sum(item.status == "success" for item in outcome.statuses)
    failures = len(outcome.statuses) - successes
    lines = [
        "Batch simulation",
        f"  Experiment: {outcome.directory.name}",
        f"  Directory: {outcome.directory}",
        f"  Successful runs: {successes}",
        f"  Failed runs: {failures}",
        "",
        "Timestamp status",
    ]
    for item in outcome.statuses:
        detail = item.message or "ok"
        location = f" [{item.run_directory}]" if item.run_directory else ""
        lines.append(f"  {item.requested}: {item.status} ({detail}){location}")
    if outcome.plot_notes:
        lines.append("")
        lines.append("Plot notes")
        for note in outcome.plot_notes:
            lines.append(f"  {note}")
    return "\n".join(lines)


def run_batch(
    datetimes: list[str],
    output_dir: Path | None = None,
    *,
    moment: datetime | None = None,
) -> BatchOutcome:
    """Run each timestamp independently. Refuse to overwrite an existing directory."""
    directory = Path(output_dir) if output_dir is not None else default_batch_directory(moment)
    if directory.exists():
        raise ExperimentDirectoryError(
            f"Refusing to overwrite existing experiment directory: {directory}"
        )
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ExperimentDirectoryError(
            f"Refusing to overwrite existing experiment directory: {directory}"
        ) from exc
    runs_root = directory / "runs"
    runs_root.mkdir()
    seen: set[str] = set()
    results: list[TrafficNetworkSimulation] = []
    statuses = [_run_one(raw, runs_root, seen, results) for raw in datetimes]
    write_experiment_tables(directory, statuses, results)
    notes = save_experiment_plots(directory, results)
    write_experiment_report(directory)
    return BatchOutcome(directory=directory, statuses=tuple(statuses), plot_notes=tuple(notes))
