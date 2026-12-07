"""Multi-timestamp figures drawn from consolidated experiment tables.

A relationship that is absent at a timestamp is left missing. It is not drawn
as correlation zero, and the series are not interpolated.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from ml.simulation.models import TrafficNetworkSimulation
from ml.simulation.visualization import _plot_relationship_network

PNG_DPI = 200
LAG_LEVELS = (1, 2, 3, 24, 168)


def _read_table(directory: Path, name: str) -> pd.DataFrame:
    path = directory / name
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def _footer(figure: plt.Figure, summary: dict) -> None:
    model = summary.get("model") or "model unavailable"
    features = summary.get("features")
    lookback = summary.get("lookback")
    feature_text = f"{features} features" if features is not None else "features unavailable"
    lookback_text = f"lookback {lookback}" if lookback is not None else "lookback unavailable"
    figure.text(
        0.5,
        0.012,
        f"{summary.get('experiment_id', 'experiment')}  |  {model}  |  {feature_text}  |  {lookback_text}",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#333333",
    )


def _save(figure: plt.Figure, path: Path, summary: dict) -> None:
    figure.tight_layout(rect=(0, 0.055, 1, 1))
    _footer(figure, summary)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _style(axis: plt.Axes) -> None:
    axis.set_axisbelow(True)
    axis.grid(axis="y", linestyle=":", color="#B0B0B0", alpha=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _timestamps(frame: pd.DataFrame) -> list[str]:
    if frame.empty or "timestamp" not in frame.columns:
        return []
    return sorted(str(value) for value in frame["timestamp"].dropna().unique())


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _record(labels: list[str], filename: str, axis: plt.Axes, extra: str = "") -> None:
    ylim = axis.get_ylim()
    labels.append(
        f"{filename}\t{axis.get_title()}\t{axis.get_ylabel()}\t{extra}ylim={ylim[0]:.1f},{ylim[1]:.1f}"
    )


def _plot_levels(junctions: pd.DataFrame, path: Path, summary: dict, labels: list[str]) -> str | None:
    if junctions.empty:
        return "historical_vs_predicted.png was not created because there are no successful junction rows."
    stamps = _timestamps(junctions)
    junction_ids = sorted(int(value) for value in junctions["junction_id"].dropna().unique())
    if not stamps or not junction_ids:
        return "historical_vs_predicted.png was not created because junction rows have no timestamps."
    columns = 2 if len(junction_ids) > 1 else 1
    rows = int(np.ceil(len(junction_ids) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 3.4 * rows), squeeze=False)
    figure.patch.set_facecolor("white")
    positions = np.arange(len(stamps))
    for index, junction_id in enumerate(junction_ids):
        axis = axes[index // columns][index % columns]
        _style(axis)
        subset = junctions.loc[junctions["junction_id"].astype(int) == junction_id].copy()
        subset["timestamp"] = subset["timestamp"].astype(str)
        historical = []
        predicted = []
        for stamp in stamps:
            match = subset.loc[subset["timestamp"] == stamp]
            if match.empty:
                historical.append(np.nan)
                predicted.append(np.nan)
                continue
            historical.append(pd.to_numeric(match["historical_traffic"], errors="coerce").iloc[0])
            predicted.append(pd.to_numeric(match["predicted_traffic"], errors="coerce").iloc[0])
        axis.plot(positions, historical, marker="o", color="#4C78A8", label="Historical")
        axis.plot(positions, predicted, marker="o", color="#F58518", label="Predicted")
        axis.set_xticks(positions)
        axis.set_xticklabels(stamps, rotation=30, ha="right")
        axis.set_ylabel("Vehicles")
        axis.set_title(f"Junction {junction_id}")
        axis.legend(frameon=False, fontsize=8)
    for axis in axes.ravel()[len(junction_ids) :]:
        axis.axis("off")
    figure.suptitle("Historical and predicted traffic over time", fontsize=13)
    first = axes[0][0]
    _record(labels, path.name, first)
    _save(figure, path, summary)
    return None


def _plot_errors(junctions: pd.DataFrame, path: Path, summary: dict, labels: list[str]) -> str | None:
    if junctions.empty or "prediction_error" not in junctions.columns:
        return "prediction_error_trend.png was not created because there are no prediction errors."
    frame = junctions.copy()
    frame["prediction_error"] = _numeric(frame, "prediction_error")
    frame = frame.dropna(subset=["prediction_error"])
    if frame.empty:
        return "prediction_error_trend.png was not created because no junction has both historical and predicted traffic."
    stamps = _timestamps(frame)
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    figure.patch.set_facecolor("white")
    _style(axis)
    axis.axhline(0, color="#444444", linewidth=0.8)
    positions = {stamp: index for index, stamp in enumerate(stamps)}
    for junction_id, subset in frame.groupby(frame["junction_id"].astype(int)):
        xs = []
        ys = []
        for _index, row in subset.iterrows():
            stamp = str(row["timestamp"])
            if stamp not in positions:
                continue
            xs.append(positions[stamp])
            ys.append(float(row["prediction_error"]))
        order = np.argsort(xs)
        axis.plot(
            np.asarray(xs)[order],
            np.asarray(ys)[order],
            marker="o",
            label=f"Junction {junction_id}",
        )
    axis.set_xticks(range(len(stamps)))
    axis.set_xticklabels(stamps, rotation=30, ha="right")
    axis.set_ylabel("Predicted minus historical (vehicles)")
    axis.set_title("Prediction error over time")
    axis.legend(frameon=False, fontsize=8)
    _record(labels, path.name, axis)
    _save(figure, path, summary)
    return None


def _plot_influence(influence: pd.DataFrame, path: Path, summary: dict, labels: list[str]) -> str | None:
    if influence.empty:
        return "influence_over_time.png was not created because there are no influence rows."
    frame = influence.copy()
    frame["incoming_influence"] = _numeric(frame, "incoming_influence")
    stamps = _timestamps(frame)
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    figure.patch.set_facecolor("white")
    _style(axis)
    positions = {stamp: index for index, stamp in enumerate(stamps)}
    drew = False
    for junction_id, subset in frame.groupby(frame["junction_id"].astype(int)):
        xs = []
        ys = []
        for _index, row in subset.iterrows():
            stamp = str(row["timestamp"])
            value = row["incoming_influence"]
            if stamp not in positions or pd.isna(value):
                continue
            xs.append(positions[stamp])
            ys.append(float(value))
        if not xs:
            continue
        drew = True
        order = np.argsort(xs)
        axis.plot(
            np.asarray(xs)[order],
            np.asarray(ys)[order],
            marker="o",
            label=f"Junction {junction_id}",
        )
    if not drew:
        plt.close(figure)
        return "influence_over_time.png was not created because no junction has a finite influence index."
    axis.set_xticks(range(len(stamps)))
    axis.set_xticklabels(stamps, rotation=30, ha="right")
    axis.set_ylabel("Influence index")
    axis.set_title("Incoming influence index over time")
    axis.legend(frameon=False, fontsize=8)
    _record(labels, path.name, axis)
    _save(figure, path, summary)
    return None


_STRENGTH_STYLES = (
    ("#4C78A8", "-"),
    ("#F58518", "--"),
    ("#54A24B", "-."),
    ("#E45756", ":"),
)


def _plot_strength(relationships: pd.DataFrame, path: Path, summary: dict, labels: list[str]) -> str | None:
    if relationships.empty:
        return "relationship_strength_over_time.png was not created because no directed relationships were exported."
    frame = relationships.copy()
    frame["relationship_strength"] = _numeric(frame, "relationship_strength")
    frame = frame.dropna(subset=["relationship_strength"])
    if frame.empty:
        return "relationship_strength_over_time.png was not created because relationship strength is missing."
    stamps = _timestamps(frame)
    sources = sorted(int(value) for value in frame["source_junction"].dropna().unique())
    if not stamps or not sources:
        return "relationship_strength_over_time.png was not created because relationship rows have no timestamps."
    columns = 2 if len(sources) > 1 else 1
    row_count = int(np.ceil(len(sources) / columns))
    figure, axes = plt.subplots(
        row_count,
        columns,
        figsize=(5.4 * columns, 3.6 * row_count),
        squeeze=False,
    )
    figure.patch.set_facecolor("white")
    positions = {stamp: index for index, stamp in enumerate(stamps)}
    for index, source in enumerate(sources):
        axis = axes[index // columns][index % columns]
        _style(axis)
        subset = frame.loc[frame["source_junction"].astype(int) == source]
        targets = sorted(int(value) for value in subset["target_junction"].dropna().unique())
        for target_index, target in enumerate(targets):
            color, linestyle = _STRENGTH_STYLES[target_index % len(_STRENGTH_STYLES)]
            aligned = [np.nan] * len(stamps)
            pair_rows = subset.loc[subset["target_junction"].astype(int) == target]
            for _row_index, row in pair_rows.iterrows():
                stamp = str(row["timestamp"])
                if stamp in positions:
                    aligned[positions[stamp]] = float(row["relationship_strength"])
            axis.plot(
                range(len(stamps)),
                aligned,
                marker="o",
                color=color,
                linestyle=linestyle,
                label=f"{source} -> {target}",
            )
        axis.set_ylim(0, 1)
        axis.set_xticks(range(len(stamps)))
        axis.set_xticklabels(stamps, rotation=30, ha="right")
        axis.set_ylabel("Absolute Pearson correlation")
        axis.set_title(f"Outgoing from junction {source}")
        axis.legend(frameon=False, fontsize=8)
    for axis in axes.ravel()[len(sources) :]:
        axis.axis("off")
    figure.suptitle("Relationship strength over time", fontsize=13)
    _record(labels, path.name, axes[0][0])
    _save(figure, path, summary)
    return None


def _plot_strength_heatmap(
    junctions: pd.DataFrame,
    relationships: pd.DataFrame,
    path: Path,
    summary: dict,
    labels: list[str],
) -> str | None:
    if relationships.empty and junctions.empty:
        return "relationship_strength_heatmap.png was not created because no directed relationships were exported."
    stamps = _timestamps(junctions) or _timestamps(relationships)
    if relationships.empty or "source_junction" not in relationships.columns:
        pairs: list[tuple[int, int]] = []
    else:
        pairs = sorted(
            {
                (int(row.source_junction), int(row.target_junction))
                for row in relationships.itertuples(index=False)
                if pd.notna(row.source_junction) and pd.notna(row.target_junction)
            }
        )
    if not stamps or not pairs:
        return "relationship_strength_heatmap.png was not created because no directed relationships were exported."
    lookup: dict[tuple[int, int, str], float] = {}
    for _index, row in relationships.iterrows():
        strength = pd.to_numeric(row.get("relationship_strength"), errors="coerce")
        if pd.isna(strength):
            continue
        lookup[(int(row["source_junction"]), int(row["target_junction"]), str(row["timestamp"]))] = float(strength)
    grid = np.full((len(pairs), len(stamps)), np.nan)
    for row_index, (source, target) in enumerate(pairs):
        for column, stamp in enumerate(stamps):
            value = lookup.get((source, target, stamp))
            if value is not None:
                grid[row_index, column] = value
    figure, axis = plt.subplots(figsize=(8.4, max(4.8, 0.38 * len(pairs) + 1.8)))
    figure.patch.set_facecolor("white")
    if np.isfinite(grid).any():
        cmap = plt.get_cmap("Blues").with_extremes(bad="#E6E6E6")
        image = axis.imshow(
            np.ma.masked_invalid(grid),
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=1,
        )
        colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        colorbar.set_label("Absolute Pearson correlation")
    else:
        axis.imshow(np.zeros_like(grid), aspect="auto", cmap=ListedColormap(["#E6E6E6"]))
    axis.set_xticks(range(len(stamps)))
    axis.set_xticklabels(stamps, rotation=30, ha="right")
    axis.set_yticks(range(len(pairs)))
    axis.set_yticklabels([f"{source} -> {target}" for source, target in pairs])
    axis.set_ylabel("Directed pair")
    axis.set_title("Relationship strength\nGray means absent, not zero correlation")
    for row_index, (source, target) in enumerate(pairs):
        for column, stamp in enumerate(stamps):
            value = lookup.get((source, target, stamp))
            axis.text(
                column,
                row_index,
                "absent" if value is None else f"{value:.4f}",
                ha="center",
                va="center",
                fontsize=7,
                color="#222222",
            )
    _record(labels, path.name, axis, extra="strength_absent_is_not_zero ")
    _save(figure, path, summary)
    return None


def _plot_lag_distribution(relationships: pd.DataFrame, path: Path, summary: dict, labels: list[str]) -> str | None:
    if relationships.empty or "selected_lag" not in relationships.columns:
        return "selected_lag_distribution.png was not created because no selected lags were exported."
    lags = pd.to_numeric(relationships["selected_lag"], errors="coerce").dropna().astype(int)
    if lags.empty:
        return "selected_lag_distribution.png was not created because no selected lags were exported."
    counts = lags.value_counts().sort_index()
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    figure.patch.set_facecolor("white")
    _style(axis)
    axis.bar([str(int(lag)) for lag in counts.index], counts.to_numpy(), color="#4C78A8", width=0.7)
    axis.set_xlabel("Selected lag (hours)")
    axis.set_ylabel("Selected relationships")
    axis.set_title("Selected lag distribution")
    _record(labels, path.name, axis)
    _save(figure, path, summary)
    return None


_STATUS_LABELS = {
    "unchanged": "Lag unchanged",
    "changed": "Lag changed",
    "absent": "Absent",
}


def _pair_status(lags: list[int | None]) -> str:
    """Classify a pair from the lags that were actually selected.

    A missing timestamp is not a selected lag, so it does not by itself make
    the pair Lag changed, and it is not treated as correlation zero.
    """
    present = [lag for lag in lags if lag is not None]
    if not present:
        return "absent"
    if len(set(present)) == 1:
        return "unchanged"
    return "changed"


def _plot_stability(
    junctions: pd.DataFrame,
    relationships: pd.DataFrame,
    path: Path,
    summary: dict,
    labels: list[str],
) -> str | None:
    if junctions.empty:
        return "relationship_stability.png was not created because there are no successful junction rows."
    stamps = _timestamps(junctions)
    junction_ids = sorted(int(value) for value in junctions["junction_id"].dropna().unique())
    if len(junction_ids) < 2 or not stamps:
        return "relationship_stability.png was not created because fewer than two junctions were exported."
    lookup: dict[tuple[int, int, str], int] = {}
    if not relationships.empty:
        for _index, row in relationships.iterrows():
            lag = pd.to_numeric(row.get("selected_lag"), errors="coerce")
            if pd.isna(lag):
                continue
            lookup[(int(row["source_junction"]), int(row["target_junction"]), str(row["timestamp"]))] = int(lag)
    pairs = [(source, target) for source in junction_ids for target in junction_ids if source != target]
    grid = np.full((len(pairs), len(stamps)), np.nan)
    row_labels = []
    for row_index, (source, target) in enumerate(pairs):
        lags: list[int | None] = []
        for column, stamp in enumerate(stamps):
            lag = lookup.get((source, target, stamp))
            lags.append(lag)
            if lag is not None:
                grid[row_index, column] = LAG_LEVELS.index(lag) if lag in LAG_LEVELS else np.nan
        row_labels.append(f"{source} -> {target}: {_STATUS_LABELS[_pair_status(lags)]}")
    figure, axis = plt.subplots(figsize=(8.4, max(4.8, 0.38 * len(pairs) + 1.6)))
    figure.patch.set_facecolor("white")
    cmap = ListedColormap(["#4C78A8", "#72B7B2", "#F58518", "#E45756", "#54A24B"]).with_extremes(
        bad="#E6E6E6"
    )
    if np.isfinite(grid).any():
        image = axis.imshow(
            np.ma.masked_invalid(grid),
            aspect="auto",
            cmap=cmap,
            vmin=-0.5,
            vmax=len(LAG_LEVELS) - 0.5,
        )
        colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        colorbar.set_ticks(range(len(LAG_LEVELS)))
        colorbar.set_ticklabels([str(lag) for lag in LAG_LEVELS])
        colorbar.set_label("Selected lag (hours)")
    else:
        axis.imshow(np.zeros_like(grid), aspect="auto", cmap=ListedColormap(["#E6E6E6"]))
    axis.set_xticks(range(len(stamps)))
    axis.set_xticklabels(stamps, rotation=30, ha="right")
    axis.set_yticks(range(len(row_labels)))
    axis.set_yticklabels(row_labels)
    axis.set_title(
        "Relationship stability across timestamps\n"
        "Lag unchanged and Lag changed use observed selected lags\n"
        "Gray means absent, not zero correlation"
    )
    axis.set_ylabel("Directed pair")
    for row_index, (source, target) in enumerate(pairs):
        for column, stamp in enumerate(stamps):
            lag = lookup.get((source, target, stamp))
            axis.text(
                column,
                row_index,
                "absent" if lag is None else str(lag),
                ha="center",
                va="center",
                fontsize=7,
                color="#222222",
            )
    _record(
        labels,
        path.name,
        axis,
        extra="absent_is_not_zero " + " | ".join(row_labels) + " ",
    )
    _save(figure, path, summary)
    return None


def save_experiment_plots(
    directory: Path,
    results: list[TrafficNetworkSimulation],
) -> list[str]:
    """Write batch figures from the consolidated CSV files and reuse the single-run network drawing."""
    plots = directory / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "experiment_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    junctions = _read_table(directory, "junction_results.csv")
    relationships = _read_table(directory, "relationship_results.csv")
    influence = _read_table(directory, "influence_results.csv")
    notes: list[str] = []
    labels: list[str] = []
    writers = (
        ("historical_vs_predicted.png", lambda path: _plot_levels(junctions, path, summary, labels)),
        ("prediction_error_trend.png", lambda path: _plot_errors(junctions, path, summary, labels)),
        ("influence_over_time.png", lambda path: _plot_influence(influence, path, summary, labels)),
        ("relationship_strength_over_time.png", lambda path: _plot_strength(relationships, path, summary, labels)),
        (
            "relationship_strength_heatmap.png",
            lambda path: _plot_strength_heatmap(junctions, relationships, path, summary, labels),
        ),
        ("selected_lag_distribution.png", lambda path: _plot_lag_distribution(relationships, path, summary, labels)),
        ("relationship_stability.png", lambda path: _plot_stability(junctions, relationships, path, summary, labels)),
    )
    for filename, writer in writers:
        path = plots / filename
        reason = writer(path)
        if reason is not None:
            notes.append(reason)
            if path.exists():
                path.unlink()
    for result in results:
        filename = "network_" + pd.Timestamp(result.timestamp).strftime("%Y-%m-%d_%H-%M") + ".png"
        saved, network_notes = _plot_relationship_network(result, plots / filename)
        notes.extend(network_notes)
        if saved:
            labels.append(f"{filename}\tDirected lagged Pearson relationships\t\t")
        elif (plots / filename).exists():
            (plots / filename).unlink()
    (plots / "figure_labels.txt").write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
    notes_path = plots / "notes.txt"
    if notes:
        notes_path.write_text("\n".join(notes) + "\n", encoding="utf-8")
    elif notes_path.exists():
        notes_path.unlink()
    return notes
