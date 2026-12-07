"""Research figures for one historical traffic-network simulation.

Traffic plots use vehicle counts. The influence figure is an index.
Relationship figures use Pearson correlation. Edges are lagged statistical
associations. They are not physical roads and they are not causal effects.
A figure is omitted when its data is missing. The reason is returned to the caller.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from ml.simulation.export import finite_float, prediction_error
from ml.simulation.models import TrafficNetworkSimulation

HISTORICAL_COLOR = "#4C78A8"
PREDICTED_COLOR = "#F58518"
INFLUENCE_COLOR = "#54A24B"
STRENGTH_COLOR = "#4C78A8"
POSITIVE_EDGE = "#4C78A8"
NEGATIVE_EDGE = "#E45756"
NODE_COLOR = "#1F4E79"
PNG_DPI = 200


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _style(axis: plt.Axes) -> None:
    axis.set_axisbelow(True)
    axis.grid(axis="y", linestyle=":", color="#B0B0B0", alpha=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _context_line(result: TrafficNetworkSimulation) -> str:
    stamp = result.timestamp.strftime("%Y-%m-%d %H:%M:%S")
    metadata = result.metadata
    return (
        f"{stamp}  |  {metadata.model}"
        f"  |  {metadata.features} features"
        f"  |  lookback {metadata.lookback}"
    )


def _finish(figure: plt.Figure, result: TrafficNetworkSimulation, path: Path, *, top: float = 1.0) -> None:
    figure.tight_layout(rect=(0, 0.055, 1, top))
    figure.text(
        0.5,
        0.012,
        _context_line(result),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#333333",
    )
    _save(figure, path)


def _plot_actual_vs_predicted(result: TrafficNetworkSimulation, path: Path) -> tuple[bool, list[str]]:
    junctions = list(result.junctions)
    if not junctions:
        return False, [
            "actual_vs_predicted.png was not created because the simulation has no junctions."
        ]
    historical = [finite_float(state.historical_traffic) for state in junctions]
    if all(value is None for value in historical):
        return False, [
            "actual_vs_predicted.png was not created because every junction is missing historical traffic."
        ]
    missing = [
        str(state.junction_id)
        for state, value in zip(junctions, historical)
        if value is None
    ]
    count = len(junctions)
    columns = 2 if count > 1 else 1
    rows = math.ceil(count / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.4 * columns, 3.3 * rows),
        squeeze=False,
    )
    figure.patch.set_facecolor("white")
    for index, state in enumerate(junctions):
        axis = axes[index // columns][index % columns]
        _style(axis)
        predicted = finite_float(state.predicted_traffic)
        observed = finite_float(state.historical_traffic)
        labels: list[str] = []
        values: list[float] = []
        colors: list[str] = []
        if observed is not None:
            labels.append("Historical")
            values.append(observed)
            colors.append(HISTORICAL_COLOR)
        if predicted is not None:
            labels.append("Predicted")
            values.append(predicted)
            colors.append(PREDICTED_COLOR)
        if values:
            axis.bar(labels, values, color=colors, width=0.65)
            upper = max(values)
            axis.set_ylim(0, upper * 1.22 if upper > 0 else 1)
        else:
            axis.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=axis.transAxes)
        error = prediction_error(state.predicted_traffic, state.historical_traffic)
        error_text = "n/a" if error is None else f"{error:+.4f}"
        axis.set_title(f"Junction {state.junction_id}\nPrediction error: {error_text}")
        axis.set_ylabel("Vehicles")
    for axis in axes.ravel()[count:]:
        axis.axis("off")
    figure.suptitle("Historical and predicted traffic by junction", fontsize=13)
    _finish(figure, result, path, top=0.92)
    notes: list[str] = []
    if missing:
        notes.append(
            "actual_vs_predicted.png omits historical bars for junctions with no historical traffic: "
            + ", ".join(missing)
            + "."
        )
    return True, notes


def _plot_junction_comparison(result: TrafficNetworkSimulation, path: Path) -> tuple[bool, list[str]]:
    """Signed prediction error across junctions.

    Historical and predicted levels are drawn once, in actual_vs_predicted.png.
    """
    junctions = list(result.junctions)
    if not junctions:
        return False, [
            "junction_traffic_comparison.png was not created because the simulation has no junctions."
        ]
    errors = [
        (state, prediction_error(state.predicted_traffic, state.historical_traffic))
        for state in junctions
    ]
    usable = [(state, error) for state, error in errors if error is not None]
    if not usable:
        return False, [
            "junction_traffic_comparison.png was not created because no junction has both historical and predicted traffic."
        ]
    missing = [str(state.junction_id) for state, error in errors if error is None]
    labels = [str(state.junction_id) for state, _error in usable]
    values = [error for _state, error in usable]
    colors = [PREDICTED_COLOR if error >= 0 else HISTORICAL_COLOR for error in values]
    positions = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    figure.patch.set_facecolor("white")
    _style(axis)
    axis.axhline(0, color="#444444", linewidth=0.8)
    axis.bar(positions, values, color=colors, width=0.62)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_xlabel("Junction")
    axis.set_ylabel("Predicted minus historical (vehicles)")
    axis.set_title("Prediction error by junction")
    span = max(abs(value) for value in values)
    if span == 0:
        span = 1.0
    axis.set_ylim(-span * 1.35, span * 1.35)
    for position, error in zip(positions, values):
        axis.text(
            position,
            error,
            f"{error:+.4f}",
            ha="center",
            va="bottom" if error >= 0 else "top",
            fontsize=8,
        )
    axis.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=PREDICTED_COLOR, label="Predicted above historical"),
            plt.Rectangle((0, 0), 1, 1, color=HISTORICAL_COLOR, label="Predicted below historical"),
        ],
        frameon=False,
    )
    _finish(figure, result, path)
    notes: list[str] = []
    if missing:
        notes.append(
            "junction_traffic_comparison.png omits junctions without both historical and predicted traffic: "
            + ", ".join(missing)
            + "."
        )
    return True, notes


def _plot_relationship_strength(result: TrafficNetworkSimulation, path: Path) -> tuple[bool, list[str]]:
    relationships = sorted(
        result.relationships,
        key=lambda item: (item.source_junction, item.target_junction, item.lag_hours),
    )
    strengths = [finite_float(item.absolute_correlation) for item in relationships]
    usable = [
        (item, strength)
        for item, strength in zip(relationships, strengths)
        if strength is not None
    ]
    if not usable:
        return False, [
            "relationship_strength.png was not created because no directed relationships were discovered."
        ]
    labels = [
        f"{item.source_junction} -> {item.target_junction} (lag {item.lag_hours} h)"
        for item, _strength in usable
    ]
    values = [strength for _item, strength in usable]
    positions = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(8.4, max(3.6, 0.48 * len(labels) + 1.4)))
    figure.patch.set_facecolor("white")
    _style(axis)
    axis.barh(positions, values, color=STRENGTH_COLOR)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xlabel("Absolute Pearson correlation (relationship strength)")
    axis.set_title("Relationship strength by directed pair")
    for position, strength in zip(positions, values):
        label = f"{strength:.4f}"
        if strength >= 0.72:
            axis.text(
                strength - 0.02,
                position,
                label,
                va="center",
                ha="right",
                color="white",
                fontsize=8,
            )
        else:
            axis.text(
                min(strength + 0.02, 0.98),
                position,
                label,
                va="center",
                ha="left",
                color="#222222",
                fontsize=8,
            )
    _finish(figure, result, path)
    return True, []


def _node_positions(junctions: list[int]) -> dict[int, tuple[float, float]]:
    count = len(junctions)
    positions: dict[int, tuple[float, float]] = {}
    for index, junction in enumerate(junctions):
        angle = math.pi / 2 - (2 * math.pi * index / count)
        positions[junction] = (math.cos(angle), math.sin(angle))
    return positions


def _plot_relationship_network(result: TrafficNetworkSimulation, path: Path) -> tuple[bool, list[str]]:
    relationships = [
        item
        for item in result.relationships
        if finite_float(item.absolute_correlation) is not None
        and finite_float(item.correlation) is not None
    ]
    if not relationships:
        return False, [
            "relationship_network.png was not created because no directed relationships were discovered."
        ]
    junction_ids = [state.junction_id for state in result.junctions]
    for item in relationships:
        if item.source_junction not in junction_ids:
            junction_ids.append(item.source_junction)
        if item.target_junction not in junction_ids:
            junction_ids.append(item.target_junction)
    if len(junction_ids) < 2:
        return False, [
            "relationship_network.png was not created because fewer than two junctions are available."
        ]
    positions = _node_positions(junction_ids)
    figure, (axis, note_axis) = plt.subplots(
        2,
        1,
        figsize=(8.4, 9.0),
        gridspec_kw={"height_ratios": [4.2, 1.5]},
    )
    figure.patch.set_facecolor("white")
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_xlim(-1.75, 1.75)
    axis.set_ylim(-1.85, 1.55)
    for item in relationships:
        strength = finite_float(item.absolute_correlation)
        correlation = finite_float(item.correlation)
        if strength is None or correlation is None:
            continue
        x1, y1 = positions[item.source_junction]
        x2, y2 = positions[item.target_junction]
        color = POSITIVE_EDGE if correlation >= 0 else NEGATIVE_EDGE
        lower_to_higher = item.source_junction < item.target_junction
        curve = 0.55 if lower_to_higher else -0.55
        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=(1.3 + 2.6 * strength) if lower_to_higher else 1.6,
            color=color,
            linestyle="solid" if lower_to_higher else (0, (1.2, 2.4)),
            connectionstyle=f"arc3,rad={curve}",
            shrinkA=22,
            shrinkB=22,
            zorder=2 if lower_to_higher else 3,
        )
        axis.add_patch(arrow)
    for junction, (x_pos, y_pos) in positions.items():
        circle = plt.Circle((x_pos, y_pos), 0.14, color=NODE_COLOR, zorder=4)
        axis.add_patch(circle)
        axis.text(
            x_pos,
            y_pos,
            str(junction),
            color="white",
            ha="center",
            va="center",
            fontsize=11,
            zorder=5,
        )
    axis.set_title(
        "Directed lagged Pearson relationships\n"
        "Statistical associations, not physical roads and not causal effects",
        fontsize=12,
        pad=12,
    )
    axis.legend(
        handles=[
            Line2D([0], [0], color=POSITIVE_EDGE, lw=2.2, label="Positive Pearson r"),
            Line2D([0], [0], color=NEGATIVE_EDGE, lw=2.2, label="Negative Pearson r"),
            Line2D([0], [0], color="#333333", lw=2.0, linestyle="solid", label="Solid: lower id to higher id"),
            Line2D(
                [0],
                [0],
                color="#333333",
                lw=2.0,
                linestyle=(0, (4, 2)),
                label="Dashed: higher id to lower id",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        frameon=False,
        ncol=2,
        fontsize=8,
    )
    note_axis.axis("off")
    ordered = sorted(
        relationships,
        key=lambda item: (item.source_junction, item.target_junction, item.lag_hours),
    )
    captions = [
        (
            f"{item.source_junction} -> {item.target_junction}: "
            f"r={finite_float(item.correlation):.2f}, lag {item.lag_hours} h"
        )
        for item in ordered
    ]
    column_count = 3 if len(captions) > 4 else 1
    per_column = math.ceil(len(captions) / column_count)
    for column in range(column_count):
        block = captions[column * per_column : (column + 1) * per_column]
        note_axis.text(
            column / column_count,
            1.0,
            "\n".join(block),
            ha="left",
            va="top",
            fontsize=8,
            family="monospace",
            transform=note_axis.transAxes,
        )
    _finish(figure, result, path, top=0.96)
    return True, []


def _plot_incoming_influence(result: TrafficNetworkSimulation, path: Path) -> tuple[bool, list[str]]:
    usable = [
        state
        for state in result.junctions
        if finite_float(state.incoming_influence) is not None
    ]
    if not usable:
        return False, [
            "incoming_influence.png was not created because no junction has a finite influence index."
        ]
    missing = [
        str(state.junction_id)
        for state in result.junctions
        if finite_float(state.incoming_influence) is None
    ]
    labels = [str(state.junction_id) for state in usable]
    values = [finite_float(state.incoming_influence) for state in usable]
    figure, axis = plt.subplots(figsize=(8.0, 4.6))
    figure.patch.set_facecolor("white")
    _style(axis)
    positions = np.arange(len(labels))
    axis.bar(positions, values, color=INFLUENCE_COLOR, width=0.62)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_xlabel("Junction")
    axis.set_ylabel("Influence index")
    axis.set_title("Incoming influence index by junction")
    finite_values = [value for value in values if value is not None]
    lower = min(0.0, min(finite_values))
    upper = max(finite_values)
    if upper == lower:
        upper = lower + 1.0
    axis.set_ylim(lower, upper + (upper - lower) * 0.18)
    for position, state, value in zip(positions, usable, finite_values):
        axis.text(
            position,
            value,
            f"{state.valid_source_count} sources",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    _finish(figure, result, path)
    notes: list[str] = []
    if missing:
        notes.append(
            "incoming_influence.png omits junctions with no finite influence index: "
            + ", ".join(missing)
            + "."
        )
    return True, notes


_PLOTS = (
    ("actual_vs_predicted.png", _plot_actual_vs_predicted),
    ("relationship_network.png", _plot_relationship_network),
    ("relationship_strength.png", _plot_relationship_strength),
    ("incoming_influence.png", _plot_incoming_influence),
    ("junction_traffic_comparison.png", _plot_junction_comparison),
)


def save_plots(result: TrafficNetworkSimulation, plots_dir: Path) -> list[str]:
    """Write the figures that have enough data. Return reasons for skips and omissions."""
    directory = Path(plots_dir)
    directory.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    for filename, writer in _PLOTS:
        path = directory / filename
        saved, plot_notes = writer(result, path)
        notes.extend(plot_notes)
        if not saved and path.exists():
            path.unlink()
    notes_path = directory / "notes.txt"
    if notes:
        notes_path.write_text("\n".join(notes) + "\n", encoding="utf-8")
    elif notes_path.exists():
        notes_path.unlink()
    return notes
