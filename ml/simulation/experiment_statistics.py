"""Descriptive summaries of one experiment's exported tables.

MAE and RMSE reuse ``regression_metrics`` on the finite predicted and historical
values in this experiment. They are not held-out test-set scores. A missing
relationship is omitted and is not treated as correlation zero.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from ml.evaluation.metrics import regression_metrics

STATISTICS_SCOPE = (
    "Descriptive summary of the finite rows exported by this experiment. "
    "It is not a held-out test-set evaluation and it does not establish "
    "model generalization or long-term relationship stability."
)


def format_stat(value: float | None) -> str:
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return "unavailable"
    return format(float(value), ".10g")


def _float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    if not math.isfinite(number):
        return None
    return number


def _integer(value: object) -> int | None:
    number = _float(value)
    if number is None or not float(number).is_integer():
        return None
    return int(number)


def _junction_sort_key(value: str) -> tuple[int, object]:
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


def _ordered_timestamps(rows: list[dict[str, str]], column: str = "timestamp") -> list[str]:
    stamps: list[str] = []
    seen: set[str] = set()
    for row in rows:
        stamp = str(row.get(column, "")).strip()
        if not stamp or stamp in seen:
            continue
        seen.add(stamp)
        stamps.append(stamp)
    return stamps


def prediction_summary(junction_rows: list[dict[str, str]] | None) -> dict[str, Any]:
    """MAE, RMSE, mean signed error, and the maximum absolute error.

    Rows without a finite predicted value and a finite historical value are
    skipped. They are not filled with zero.
    """
    usable: list[dict[str, Any]] = []
    for index, row in enumerate(junction_rows or []):
        predicted = _float(row.get("predicted_traffic"))
        historical = _float(row.get("historical_traffic"))
        if predicted is None or historical is None:
            continue
        error = predicted - historical
        usable.append(
            {
                "index": index,
                "timestamp": str(row.get("timestamp", "")).strip(),
                "junction_id": str(row.get("junction_id", "")).strip(),
                "predicted": predicted,
                "historical": historical,
                "error": error,
                "absolute_error": abs(error),
            }
        )
    empty: dict[str, Any] = {
        "observation_count": 0,
        "overall_mae": None,
        "overall_rmse": None,
        "per_junction": [],
        "maximum_absolute_error": None,
    }
    if not usable:
        return empty
    overall = regression_metrics(
        np.array([item["historical"] for item in usable], dtype=np.float64),
        np.array([item["predicted"] for item in usable], dtype=np.float64),
    )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in usable:
        grouped.setdefault(item["junction_id"], []).append(item)
    per_junction = []
    for junction_id in sorted(grouped, key=_junction_sort_key):
        items = grouped[junction_id]
        metrics = regression_metrics(
            np.array([item["historical"] for item in items], dtype=np.float64),
            np.array([item["predicted"] for item in items], dtype=np.float64),
        )
        signed = float(np.mean([item["error"] for item in items]))
        per_junction.append(
            {
                "junction_id": junction_id,
                "observation_count": len(items),
                "mae": metrics["MAE"],
                "rmse": metrics["RMSE"],
                "mean_signed_error": signed,
            }
        )
    maximum = usable[0]
    for item in usable[1:]:
        if item["absolute_error"] > maximum["absolute_error"]:
            maximum = item
    return {
        "observation_count": len(usable),
        "overall_mae": overall["MAE"],
        "overall_rmse": overall["RMSE"],
        "per_junction": per_junction,
        "maximum_absolute_error": {
            "timestamp": maximum["timestamp"],
            "junction_id": maximum["junction_id"],
            "prediction_error": maximum["error"],
            "absolute_prediction_error": maximum["absolute_error"],
        },
    }


def relationship_summary(
    relationship_rows: list[dict[str, str]] | None,
    timestamps: list[str] | None = None,
) -> dict[str, Any]:
    """Counts, strength mean and standard deviation, lag frequency, and lag changes.

    Standard deviation is the population standard deviation (ddof=0) of the
    observed strengths. It is omitted when fewer than two strengths exist.
    A pair with no row at a timestamp is absent. It is not a strength of zero
    and it is not, by itself, a lag change.
    """
    rows = relationship_rows or []
    stamps: list[str] = []
    seen: set[str] = set()
    for stamp in timestamps or []:
        text = str(stamp).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        stamps.append(text)
    for stamp in _ordered_timestamps(rows):
        if stamp not in seen:
            seen.add(stamp)
            stamps.append(stamp)

    counts: Counter[str] = Counter()
    strengths: list[float] = []
    lag_counts: Counter[int] = Counter()
    by_pair: dict[tuple[str, str], list[tuple[str, int]]] = {}
    for row in rows:
        source = str(row.get("source_junction", "")).strip()
        target = str(row.get("target_junction", "")).strip()
        stamp = str(row.get("timestamp", "")).strip()
        if not source or not target or not stamp:
            continue
        counts[stamp] += 1
        if stamp not in seen:
            seen.add(stamp)
            stamps.append(stamp)
        strength = _float(row.get("relationship_strength"))
        if strength is None:
            strength = _float(row.get("absolute_correlation"))
        if strength is not None:
            strengths.append(strength)
        lag = _integer(row.get("selected_lag"))
        if lag is None:
            continue
        lag_counts[lag] += 1
        by_pair.setdefault((source, target), []).append((stamp, lag))

    strength_array = np.asarray(strengths, dtype=np.float64)
    mean_strength = float(strength_array.mean()) if strength_array.size else None
    strength_std = float(strength_array.std(ddof=0)) if strength_array.size >= 2 else None
    lag_total = sum(lag_counts.values())
    lag_frequency = [
        {
            "selected_lag": lag,
            "count": count,
            "percentage": (100.0 * count / lag_total) if lag_total else None,
        }
        for lag, count in sorted(lag_counts.items())
    ]
    changes = []
    unchanged = []
    for (source, target), samples in sorted(by_pair.items(), key=lambda item: _pair_sort(item[0])):
        entry = {
            "source_junction": source,
            "target_junction": target,
            "observations": [
                {"timestamp": stamp, "selected_lag": lag} for stamp, lag in samples
            ],
        }
        if len({lag for _stamp, lag in samples}) > 1:
            changes.append(entry)
        else:
            unchanged.append(entry)
    return {
        "relationship_count_per_timestamp": [
            {"timestamp": stamp, "relationship_count": int(counts[stamp])} for stamp in stamps
        ],
        "strength_observation_count": len(strengths),
        "mean_relationship_strength": mean_strength,
        "relationship_strength_standard_deviation": strength_std,
        "standard_deviation_definition": (
            "population standard deviation (ddof=0) of observed relationship strengths; "
            "missing pairs are excluded and are not entered as zero"
        ),
        "selected_lag_frequency": lag_frequency,
        "lag_change_count": len(changes),
        "lag_unchanged_count": len(unchanged),
        "lag_changes": changes,
        "lag_unchanged": unchanged,
    }


def _pair_sort(pair: tuple[str, str]) -> tuple[tuple[int, object], tuple[int, object]]:
    return (_junction_sort_key(pair[0]), _junction_sort_key(pair[1]))


def build_experiment_statistics(
    junction_rows: list[dict[str, str]] | None,
    relationship_rows: list[dict[str, str]] | None,
) -> dict[str, Any]:
    """Prediction and relationship summaries for one exported experiment."""
    junctions = list(junction_rows or [])
    relationships = list(relationship_rows or [])
    return {
        "scope": STATISTICS_SCOPE,
        "prediction": prediction_summary(junctions),
        "relationships": relationship_summary(relationships, _ordered_timestamps(junctions)),
    }
