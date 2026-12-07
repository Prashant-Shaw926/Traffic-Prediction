"""Write a TrafficNetworkSimulation to JSON and CSV.

Relationship strength in the CSV is JunctionRelationship.absolute_correlation.
Prediction error is predicted_traffic minus historical_traffic when both are
finite. It is a reporting difference for that hour, not an evaluation metric.
Non-finite floats are written as null or as empty CSV cells.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from backend.services.simulation_api import serialize_simulation
from backend.utils.responses import isoformat
from ml.simulation.models import TrafficNetworkSimulation


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_run_directory(timestamp: object) -> Path:
    """Return results/simulation_runs/YYYY-MM-DD_HH-MM under the repository root."""
    stamp = pd.Timestamp(timestamp)
    folder = stamp.strftime("%Y-%m-%d_%H-%M")
    return repo_root() / "results" / "simulation_runs" / folder


def finite_float(value: object) -> float | None:
    """Return a finite float, or None for missing and non-finite values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def prediction_error(predicted: object, historical: object) -> float | None:
    """Return predicted minus historical when both values are finite."""
    predicted_value = finite_float(predicted)
    historical_value = finite_float(historical)
    if predicted_value is None or historical_value is None:
        return None
    error = predicted_value - historical_value
    if not math.isfinite(error):
        return None
    return error


def _sanitize(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    if isinstance(value, dict):
        return {key: _sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    return value


def simulation_payload(result: TrafficNetworkSimulation) -> dict[str, Any]:
    """Build a JSON-ready document. Non-finite floats become null."""
    payload = serialize_simulation(result)
    states = {state.junction_id: state for state in result.junctions}
    junctions: list[dict[str, Any]] = []
    for row in payload["junctions"]:
        state = states[int(row["junction_id"])]
        junctions.append(
            {
                "junction_id": row["junction_id"],
                "predicted_traffic": row["predicted_traffic"],
                "historical_traffic": row["historical_traffic"],
                "prediction_error": prediction_error(
                    state.predicted_traffic,
                    state.historical_traffic,
                ),
                "incoming_influence": row["incoming_influence"],
                "valid_source_count": row["valid_source_count"],
            }
        )
    payload["junctions"] = sorted(junctions, key=lambda row: int(row["junction_id"]))
    payload["relationships"] = sorted(
        payload["relationships"],
        key=lambda row: (
            int(row["source_junction"]),
            int(row["target_junction"]),
            int(row["lag_hours"]),
        ),
    )
    influence = payload["influence_result"]
    influence["junction_influences"] = sorted(
        influence["junction_influences"],
        key=lambda row: int(row["junction_id"]),
    )
    influence["excluded_contributions"] = sorted(
        influence["excluded_contributions"],
        key=lambda row: (
            int(row["target_junction"]),
            int(row["source_junction"]),
            int(row["lag_hours"]),
        ),
    )
    return _sanitize(payload)


def _csv_cell(value: object) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        number = finite_float(value)
        if number is None:
            return ""
        return format(number, ".10g")
    return str(value)


def _write_csv(path: Path, headers: tuple[str, ...], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(headers)
        for row in rows:
            writer.writerow([_csv_cell(cell) for cell in row])


def junction_rows(result: TrafficNetworkSimulation) -> list[list[object]]:
    """One row per junction, ordered by junction id."""
    timestamp = isoformat(result.timestamp)
    ordered = sorted(result.junctions, key=lambda state: state.junction_id)
    rows: list[list[object]] = []
    for state in ordered:
        rows.append(
            [
                timestamp,
                state.junction_id,
                finite_float(state.predicted_traffic),
                finite_float(state.historical_traffic),
                prediction_error(state.predicted_traffic, state.historical_traffic),
                finite_float(state.incoming_influence),
                state.valid_source_count,
            ]
        )
    return rows


def relationship_rows(result: TrafficNetworkSimulation) -> list[list[object]]:
    """One row per directed relationship, ordered by source then target.

    relationship_strength is absolute_correlation.
    """
    ordered = sorted(
        result.relationships,
        key=lambda item: (item.source_junction, item.target_junction, item.lag_hours),
    )
    rows: list[list[object]] = []
    for item in ordered:
        rows.append(
            [
                item.source_junction,
                item.target_junction,
                finite_float(item.correlation),
                item.lag_hours,
                finite_float(item.absolute_correlation),
                item.paired_observations,
                isoformat(item.window_start),
                isoformat(item.window_end),
            ]
        )
    return rows


JUNCTION_COLUMNS = (
    "timestamp",
    "junction_id",
    "predicted_traffic",
    "historical_traffic",
    "prediction_error",
    "incoming_influence",
    "valid_source_count",
)

RELATIONSHIP_COLUMNS = (
    "source_junction",
    "target_junction",
    "correlation",
    "selected_lag",
    "relationship_strength",
    "paired_observations",
    "window_start",
    "window_end",
)


@dataclass(frozen=True)
class SimulationExport:
    directory: Path
    simulation_json: Path | None
    junction_summary_csv: Path | None
    relationships_csv: Path | None
    plot_directory: Path | None
    plot_notes: tuple[str, ...]


def export_simulation(
    result: TrafficNetworkSimulation,
    output_dir: Path,
    *,
    write_json: bool = True,
    write_csv: bool = True,
    write_plots: bool = True,
) -> SimulationExport:
    """Create the run directory and write the requested files inside it."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    json_path: Path | None = None
    junction_path: Path | None = None
    relationship_path: Path | None = None
    plot_directory: Path | None = None
    plot_notes: tuple[str, ...] = ()

    if write_json:
        json_path = directory / "simulation.json"
        payload = simulation_payload(result)
        json_path.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if write_csv:
        junction_path = directory / "junction_summary.csv"
        relationship_path = directory / "relationships.csv"
        _write_csv(junction_path, JUNCTION_COLUMNS, junction_rows(result))
        _write_csv(relationship_path, RELATIONSHIP_COLUMNS, relationship_rows(result))
    if write_plots:
        from ml.simulation.visualization import save_plots

        plot_directory = directory / "plots"
        plot_notes = tuple(save_plots(result, plot_directory))

    return SimulationExport(
        directory=directory,
        simulation_json=json_path,
        junction_summary_csv=junction_path,
        relationships_csv=relationship_path,
        plot_directory=plot_directory,
        plot_notes=plot_notes,
    )
