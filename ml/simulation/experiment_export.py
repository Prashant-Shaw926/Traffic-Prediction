"""Consolidated tables for one multi-timestamp simulation experiment.

Rows come from successful TrafficNetworkSimulation results only.
A failed timestamp is a status row. It does not add junction or relationship rows.
relationship_strength is absolute_correlation. The influence index stays separate.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from backend.utils.responses import isoformat
from ml.simulation.data_provider import load_historical_traffic
from ml.simulation.experiment_statistics import (
    build_experiment_statistics,
    format_stat,
)
from ml.simulation.export import _write_csv, finite_float, prediction_error
from ml.simulation.models import TrafficNetworkSimulation


@dataclass(frozen=True)
class TimestampStatus:
    requested: str
    status: str
    message: str
    run_directory: str | None


JUNCTION_RESULT_COLUMNS = (
    "timestamp",
    "junction_id",
    "predicted_traffic",
    "historical_traffic",
    "prediction_error",
    "absolute_prediction_error",
    "incoming_influence",
    "valid_source_count",
)

RELATIONSHIP_RESULT_COLUMNS = (
    "timestamp",
    "source_junction",
    "target_junction",
    "correlation",
    "absolute_correlation",
    "selected_lag",
    "relationship_strength",
)

INFLUENCE_RESULT_COLUMNS = (
    "timestamp",
    "junction_id",
    "incoming_influence",
    "valid_source_count",
)

RUN_STATUS_COLUMNS = (
    "requested_datetime",
    "status",
    "message",
    "run_directory",
)


def observed_dataset_range() -> dict[str, str] | None:
    """Observed min and max DateTime in the raw traffic file."""
    history = load_historical_traffic()
    if history.empty:
        return None
    start = pd.Timestamp(history["DateTime"].min())
    end = pd.Timestamp(history["DateTime"].max())
    return {
        "start": start.strftime("%Y-%m-%d %H:%M:%S"),
        "end": end.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _junction_result_rows(results: list[TrafficNetworkSimulation]) -> list[list[object]]:
    rows: list[list[object]] = []
    for result in results:
        timestamp = isoformat(result.timestamp)
        for state in sorted(result.junctions, key=lambda item: item.junction_id):
            error = prediction_error(state.predicted_traffic, state.historical_traffic)
            absolute_error = None if error is None else abs(error)
            rows.append(
                [
                    timestamp,
                    state.junction_id,
                    finite_float(state.predicted_traffic),
                    finite_float(state.historical_traffic),
                    error,
                    absolute_error,
                    finite_float(state.incoming_influence),
                    state.valid_source_count,
                ]
            )
    return rows


def _relationship_result_rows(results: list[TrafficNetworkSimulation]) -> list[list[object]]:
    rows: list[list[object]] = []
    for result in results:
        timestamp = isoformat(result.timestamp)
        ordered = sorted(
            result.relationships,
            key=lambda item: (item.source_junction, item.target_junction, item.lag_hours),
        )
        for item in ordered:
            strength = finite_float(item.absolute_correlation)
            rows.append(
                [
                    timestamp,
                    item.source_junction,
                    item.target_junction,
                    finite_float(item.correlation),
                    strength,
                    item.lag_hours,
                    strength,
                ]
            )
    return rows


def _influence_result_rows(results: list[TrafficNetworkSimulation]) -> list[list[object]]:
    rows: list[list[object]] = []
    for result in results:
        timestamp = isoformat(result.timestamp)
        for state in sorted(result.junctions, key=lambda item: item.junction_id):
            rows.append(
                [
                    timestamp,
                    state.junction_id,
                    finite_float(state.incoming_influence),
                    state.valid_source_count,
                ]
            )
    return rows


def _status_rows(statuses: list[TimestampStatus]) -> list[list[object]]:
    return [
        [item.requested, item.status, item.message, item.run_directory or ""]
        for item in statuses
    ]


def experiment_summary(
    directory: Path,
    statuses: list[TimestampStatus],
    results: list[TrafficNetworkSimulation],
) -> dict[str, Any]:
    """JSON summary. Model fields stay null when every timestamp failed."""
    successes = [item for item in statuses if item.status == "success"]
    failures = [item for item in statuses if item.status != "success"]
    if not statuses or not successes:
        status = "failed"
    elif failures:
        status = "partial"
    else:
        status = "completed"
    metadata = results[0].metadata if results else None
    return {
        "experiment_id": directory.name,
        "requested_timestamps": [item.requested for item in statuses],
        "successful_runs": len(successes),
        "failed_runs": len(failures),
        "successful_timestamps": [item.requested for item in successes],
        "failed_timestamps": [
            {"requested": item.requested, "message": item.message} for item in failures
        ],
        "model": None if metadata is None else metadata.model,
        "features": None if metadata is None else metadata.features,
        "lookback": None if metadata is None else metadata.lookback,
        "supported_lags": None if metadata is None else list(metadata.supported_lags),
        "dataset_range": observed_dataset_range(),
        "relationship_method": None if metadata is None else metadata.relationship_method,
        "status": status,
    }


def write_experiment_tables(
    directory: Path,
    statuses: list[TimestampStatus],
    results: list[TrafficNetworkSimulation],
) -> dict[str, Any]:
    """Write the summary and the four consolidated tables inside directory."""
    directory.mkdir(parents=True, exist_ok=True)
    summary = experiment_summary(directory, statuses, results)
    summary_path = directory / "experiment_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_csv(
        directory / "junction_results.csv",
        JUNCTION_RESULT_COLUMNS,
        _junction_result_rows(results),
    )
    _write_csv(
        directory / "relationship_results.csv",
        RELATIONSHIP_RESULT_COLUMNS,
        _relationship_result_rows(results),
    )
    _write_csv(
        directory / "influence_results.csv",
        INFLUENCE_RESULT_COLUMNS,
        _influence_result_rows(results),
    )
    _write_csv(
        directory / "run_status.csv",
        RUN_STATUS_COLUMNS,
        _status_rows(statuses),
    )
    return summary


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _dataset_range_text(value: object) -> str:
    if not isinstance(value, dict):
        return "unavailable"
    start = value.get("start")
    end = value.get("end")
    if not start or not end:
        return "unavailable"
    return f"{start} to {end}"


def _cell(row: dict[str, str], key: str) -> str:
    value = row.get(key, "")
    return value if value else "missing"


def _write_statistics(directory: Path, statistics: dict[str, Any]) -> None:
    (directory / "experiment_statistics.json").write_text(
        json.dumps(statistics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _prediction_summary_lines(
    statistics: dict[str, Any],
    junctions: list[dict[str, str]],
) -> list[str]:
    prediction = statistics["prediction"]
    lines = [
        "Overall MAE and RMSE use the same formulas as `ml/evaluation/metrics.py` on the finite predicted and historical values in this folder. They describe only those junction-hours. They are not the project's held-out RMSE, MAE, MAPE, or R², and they do not establish model generalization.",
        "",
    ]
    if prediction["observation_count"] == 0:
        lines.append(
            "Prediction-error findings are pending because no successful hour has both historical and predicted traffic."
        )
        return lines
    lines.extend(
        [
            f"- Finite junction-hours: {prediction['observation_count']}",
            f"- Overall MAE: {format_stat(prediction['overall_mae'])}",
            f"- Overall RMSE: {format_stat(prediction['overall_rmse'])}",
            "",
            "Mean signed error is predicted traffic minus historical traffic, averaged inside one junction. A positive value means the prediction is higher than the historical count on average in this experiment.",
            "",
        ]
    )
    for item in prediction["per_junction"]:
        lines.append(
            "- "
            f"Junction {item['junction_id']}: "
            f"MAE {format_stat(item['mae'])}, "
            f"RMSE {format_stat(item['rmse'])}, "
            f"mean signed error {format_stat(item['mean_signed_error'])}, "
            f"observations {item['observation_count']}."
        )
    maximum = prediction["maximum_absolute_error"]
    exported = next(
        (
            row
            for row in junctions
            if row.get("timestamp") == maximum["timestamp"]
            and row.get("junction_id") == maximum["junction_id"]
            and row.get("prediction_error")
        ),
        None,
    )
    lines.append("")
    if exported is not None:
        lines.append(
            "- Largest absolute error in this experiment: "
            f"junction {exported['junction_id']} at {exported['timestamp']}, "
            f"prediction error {exported['prediction_error']}, "
            f"absolute error {exported['absolute_prediction_error']}."
        )
    else:
        lines.append(
            "- Largest absolute error in this experiment: "
            f"junction {maximum['junction_id']} at {maximum['timestamp']}, "
            f"prediction error {format_stat(maximum['prediction_error'])}, "
            f"absolute error {format_stat(maximum['absolute_prediction_error'])}."
        )
    lines.extend(["", "Per-hour prediction error, quoted from `junction_results.csv`:", ""])
    for row in junctions:
        if not row.get("prediction_error"):
            continue
        lines.append(
            f"- {row['timestamp']} junction {row['junction_id']}: prediction error {row['prediction_error']}."
        )
    return lines


def _relationship_summary_lines(
    statistics: dict[str, Any],
    relationships: list[dict[str, str]],
) -> list[str]:
    summary = statistics["relationships"]
    lines = [
        "Relationship strength is the absolute Pearson correlation. A missing pair is not a correlation of zero. These edges are lagged statistical associations, not physical roads and not causal effects.",
        "",
        "### Relationship strength summary",
        "",
    ]
    if summary["strength_observation_count"] == 0 and not summary["relationship_count_per_timestamp"]:
        lines.append("Relationship findings are pending because no successful run discovered a relationship.")
        return lines
    if not summary["relationship_count_per_timestamp"]:
        lines.append("Relationship counts are pending because no timestamp was exported.")
    else:
        lines.append("Relationship count per timestamp:")
        lines.append("")
        for item in summary["relationship_count_per_timestamp"]:
            lines.append(
                f"- {item['timestamp']}: {item['relationship_count']} relationships."
            )
    lines.extend(
        [
            "",
            f"- Mean relationship strength: {format_stat(summary['mean_relationship_strength'])}",
            f"- Standard deviation of relationship strength: {format_stat(summary['relationship_strength_standard_deviation'])}",
            "- The standard deviation is the population standard deviation (ddof=0) of the observed strengths. Missing relationships are excluded and are not entered as zero.",
            "",
            "### Lag distribution",
            "",
        ]
    )
    if not summary["selected_lag_frequency"]:
        lines.append("Selected-lag findings are pending because no finite selected lag was exported.")
    else:
        for item in summary["selected_lag_frequency"]:
            lines.append(
                f"- {item['selected_lag']} h: {item['count']} selections "
                f"({format_stat(item['percentage'])}%)."
            )
    lines.extend(["", "### Relationship stability", ""])
    lines.append(
        f"- Relationship lag-change count: {summary['lag_change_count']}"
    )
    lines.append(
        f"- Directed pairs whose observed selected lag stayed the same: {summary['lag_unchanged_count']}"
    )
    lines.append(
        "- Lag unchanged means every observed selected lag for that directed pair is the same. Lag changed means those observed lags differ. A timestamp with no row for the pair is an absence, not a lag change and not a correlation of zero."
    )
    lines.append(
        "- These timestamps do not establish long-term relationship stability."
    )
    if summary["lag_changes"]:
        lines.append("")
        for item in summary["lag_changes"]:
            detail = ", ".join(
                f"{sample['timestamp']} lag {sample['selected_lag']}"
                for sample in item["observations"]
            )
            lines.append(
                f"- Selected lag changed for {item['source_junction']} -> {item['target_junction']}: {detail}."
            )
    if relationships:
        lines.extend(["", "Exported relationships, quoted from `relationship_results.csv`:", ""])
        for row in relationships:
            lines.append(
                "- "
                f"{row['timestamp']} {row['source_junction']} -> {row['target_junction']}: "
                f"r={_cell(row, 'correlation')}, "
                f"|r|={_cell(row, 'absolute_correlation')}, "
                f"lag {row['selected_lag']} h."
            )
    return lines


def _finding_lines(statistics: dict[str, Any]) -> list[str]:
    prediction = statistics["prediction"]
    relationships = statistics["relationships"]
    lines: list[str] = []
    if prediction["observation_count"] == 0:
        lines.append(
            "- Prediction findings are pending because no finite historical and predicted pair was exported."
        )
    else:
        maximum = prediction["maximum_absolute_error"]
        lines.append(
            "- "
            f"Across {prediction['observation_count']} finite junction-hours, "
            f"descriptive MAE is {format_stat(prediction['overall_mae'])} and "
            f"descriptive RMSE is {format_stat(prediction['overall_rmse'])}."
        )
        lines.append(
            "- "
            f"The largest absolute error is junction {maximum['junction_id']} "
            f"at {maximum['timestamp']} "
            f"(absolute error {format_stat(maximum['absolute_prediction_error'])})."
        )
    if relationships["strength_observation_count"] == 0:
        lines.append("- Relationship-strength findings are pending because no finite strength was exported.")
    else:
        lines.append(
            "- "
            f"Mean relationship strength is {format_stat(relationships['mean_relationship_strength'])}. "
            "Missing pairs are excluded from that mean and are not counted as zero."
        )
        lines.append(
            "- "
            f"{relationships['lag_change_count']} directed pair(s) changed selected lag "
            "among the timestamps where that pair was observed."
        )
    lines.extend(
        [
            "- Pearson correlation is not causation. The edges are lagged statistical associations, not physical roads.",
            "- These findings describe only the timestamps in this experiment. They do not establish long-term relationship stability or model generalization.",
        ]
    )
    return lines


def write_experiment_report(directory: Path) -> Path:
    """Write report.md from the consolidated files. Numbers are copied from those files."""
    summary = json.loads((directory / "experiment_summary.json").read_text(encoding="utf-8"))
    junctions = _read_csv(directory / "junction_results.csv")
    relationships = _read_csv(directory / "relationship_results.csv")
    influences = _read_csv(directory / "influence_results.csv")
    statuses = _read_csv(directory / "run_status.csv")
    statistics = build_experiment_statistics(junctions, relationships)
    _write_statistics(directory, statistics)
    plot_dir = directory / "plots"
    plot_names = sorted(path.name for path in plot_dir.glob("*.png")) if plot_dir.is_dir() else []

    lines = [
        f"# Simulation experiment {summary['experiment_id']}",
        "",
        "This report quotes `experiment_summary.json`, `experiment_statistics.json`, and the consolidated CSV files in this folder. It does not replace the held-out test-set RMSE, MAE, MAPE, or R² reports.",
        "",
        "## Experiment configuration",
        "",
        f"- Experiment id: {summary['experiment_id']}",
        f"- Status: {summary['status']}",
        f"- Requested timestamps: {', '.join(summary['requested_timestamps']) or 'none'}",
        f"- Successful runs: {summary['successful_runs']}",
        f"- Failed runs: {summary['failed_runs']}",
        f"- Model: {summary['model'] if summary['model'] is not None else 'unavailable'}",
        f"- Features: {summary['features'] if summary['features'] is not None else 'unavailable'}",
        f"- Lookback: {summary['lookback'] if summary['lookback'] is not None else 'unavailable'}",
        f"- Supported lags: {summary['supported_lags'] if summary['supported_lags'] is not None else 'unavailable'}",
        f"- Relationship method: {summary['relationship_method'] if summary['relationship_method'] is not None else 'unavailable'}",
        f"- Dataset range: {_dataset_range_text(summary.get('dataset_range'))}",
        "",
        "## Run status",
        "",
    ]
    if not statuses:
        lines.append("No timestamps were requested.")
    for row in statuses:
        message = row["message"] or "ok"
        lines.append(f"- {row['requested_datetime']}: {row['status']} ({message})")
    lines.extend(["", "## Prediction error summary", ""])
    lines.extend(_prediction_summary_lines(statistics, junctions))
    lines.extend(["", "## Per-junction summary", ""])
    if not junctions:
        lines.append("Numerical junction findings are pending because this experiment has no successful simulation.")
    else:
        for row in junctions:
            lines.append(
                "- "
                f"{row['timestamp']} junction {row['junction_id']}: "
                f"predicted {_cell(row, 'predicted_traffic')}, "
                f"historical {_cell(row, 'historical_traffic')}, "
                f"prediction error {_cell(row, 'prediction_error')}, "
                f"absolute error {_cell(row, 'absolute_prediction_error')}, "
                f"influence index {_cell(row, 'incoming_influence')}, "
                f"valid sources {_cell(row, 'valid_source_count')}."
            )
    lines.extend(["", "## Relationship analysis", ""])
    lines.extend(_relationship_summary_lines(statistics, relationships))
    lines.extend(["", "## Influence analysis", ""])
    lines.append(
        "The influence index is sum(absolute correlation × source traffic at T − lag). It is not a vehicle count."
    )
    lines.append("")
    if not influences:
        lines.append("Influence findings are pending because this experiment has no successful simulation.")
    else:
        for row in influences:
            lines.append(
                "- "
                f"{row['timestamp']} junction {row['junction_id']}: "
                f"influence index {_cell(row, 'incoming_influence')}, "
                f"valid sources {_cell(row, 'valid_source_count')}."
            )
    lines.extend(["", "## Important findings", ""])
    lines.extend(_finding_lines(statistics))
    lines.extend(["", "## Visualization references", ""])
    if not plot_names:
        lines.append("No experiment figures were written.")
    else:
        for name in plot_names:
            lines.append(f"- `plots/{name}`")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Pearson correlation is not causation. Discovered edges are not verified physical roads.",
            "- A pair that is absent at a timestamp is omitted. It is not stored or plotted as correlation zero.",
            "- Failed timestamps are listed in run status and are not given invented traffic, influence, or correlation values.",
            "- Per-hour prediction error in this folder is not the project's held-out RMSE, MAE, MAPE, or R².",
            "- Descriptive MAE and RMSE in this report summarize only the exported junction-hours. They are not the held-out test-set metrics and do not establish model generalization.",
            "- A handful of timestamps does not establish long-term relationship stability.",
            "",
            "## Reproducibility",
            "",
            "From the repository root, with the project virtual environment:",
            "",
            "```powershell",
            '$env:KERAS_BACKEND="torch"',
            ".\\.venv\\Scripts\\python.exe -m ml.simulation.cli batch --datetimes "
            + " ".join(f'"{item}"' for item in summary["requested_timestamps"]),
            "```",
            "",
            "That command creates a new `results/simulation_experiments/batch_YYYYMMDD_HHMMSS/` directory. It does not overwrite an existing experiment directory.",
            "",
        ]
    )
    path = directory / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
