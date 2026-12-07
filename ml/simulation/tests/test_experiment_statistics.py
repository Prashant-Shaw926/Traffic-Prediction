"""Descriptive experiment summaries. These tests do not load the neural network."""

from __future__ import annotations

import csv
import math
import unittest
from pathlib import Path

import numpy as np

from ml.evaluation.metrics import regression_metrics
from ml.simulation.experiment_plots import _pair_status
from ml.simulation.experiment_statistics import (
    build_experiment_statistics,
    format_stat,
    prediction_summary,
    relationship_summary,
)
from ml.simulation.export import repo_root

REAL_EXPERIMENT = repo_root() / "results" / "simulation_experiments" / "batch_20261207_115552"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class ExperimentStatisticsTests(unittest.TestCase):
    def test_overall_and_per_junction_error_summaries(self) -> None:
        rows = [
            {
                "timestamp": "2017-06-15T10:00:00",
                "junction_id": "1",
                "predicted_traffic": "11",
                "historical_traffic": "10",
            },
            {
                "timestamp": "2017-06-20T10:00:00",
                "junction_id": "1",
                "predicted_traffic": "13",
                "historical_traffic": "10",
            },
            {
                "timestamp": "2017-06-15T10:00:00",
                "junction_id": "2",
                "predicted_traffic": "8",
                "historical_traffic": "10",
            },
        ]
        summary = prediction_summary(rows)
        expected = regression_metrics(np.array([10.0, 10.0, 10.0]), np.array([11.0, 13.0, 8.0]))
        self.assertEqual(summary["observation_count"], 3)
        self.assertAlmostEqual(summary["overall_mae"], 2.0)
        self.assertAlmostEqual(summary["overall_mae"], expected["MAE"])
        self.assertAlmostEqual(summary["overall_rmse"], math.sqrt(14.0 / 3.0))
        self.assertAlmostEqual(summary["overall_rmse"], expected["RMSE"])
        by_junction = {item["junction_id"]: item for item in summary["per_junction"]}
        self.assertAlmostEqual(by_junction["1"]["mae"], 2.0)
        self.assertAlmostEqual(by_junction["1"]["rmse"], math.sqrt(5.0))
        self.assertAlmostEqual(by_junction["1"]["mean_signed_error"], 2.0)
        self.assertEqual(by_junction["1"]["observation_count"], 2)
        self.assertAlmostEqual(by_junction["2"]["mae"], 2.0)
        self.assertAlmostEqual(by_junction["2"]["rmse"], 2.0)
        self.assertAlmostEqual(by_junction["2"]["mean_signed_error"], -2.0)
        maximum = summary["maximum_absolute_error"]
        self.assertEqual(maximum["junction_id"], "1")
        self.assertEqual(maximum["timestamp"], "2017-06-20T10:00:00")
        self.assertAlmostEqual(maximum["absolute_prediction_error"], 3.0)
        self.assertAlmostEqual(maximum["prediction_error"], 3.0)

    def test_maximum_error_keeps_the_first_row_when_absolute_errors_tie(self) -> None:
        rows = [
            {
                "timestamp": "t1",
                "junction_id": "1",
                "predicted_traffic": "12",
                "historical_traffic": "10",
            },
            {
                "timestamp": "t2",
                "junction_id": "2",
                "predicted_traffic": "8",
                "historical_traffic": "10",
            },
        ]
        maximum = prediction_summary(rows)["maximum_absolute_error"]
        self.assertEqual(maximum["timestamp"], "t1")
        self.assertEqual(maximum["junction_id"], "1")

    def test_missing_and_invalid_predictions_are_excluded(self) -> None:
        rows = [
            {
                "timestamp": "t1",
                "junction_id": "1",
                "predicted_traffic": "",
                "historical_traffic": "10",
            },
            {
                "timestamp": "t1",
                "junction_id": "2",
                "predicted_traffic": "inf",
                "historical_traffic": "10",
            },
            {
                "timestamp": "t1",
                "junction_id": "3",
                "predicted_traffic": "not-a-number",
                "historical_traffic": "10",
            },
            {
                "timestamp": "t1",
                "junction_id": "4",
                "predicted_traffic": "11",
                "historical_traffic": "",
            },
        ]
        summary = prediction_summary(rows)
        self.assertEqual(summary["observation_count"], 0)
        self.assertIsNone(summary["overall_mae"])
        self.assertIsNone(summary["overall_rmse"])
        self.assertEqual(summary["per_junction"], [])
        self.assertIsNone(summary["maximum_absolute_error"])
        self.assertEqual(format_stat(None), "unavailable")
        self.assertEqual(prediction_summary(None)["observation_count"], 0)
        self.assertEqual(prediction_summary([])["observation_count"], 0)

    def test_relationship_counts_strength_lag_frequency_and_lag_changes(self) -> None:
        rows = [
            {
                "timestamp": "t1",
                "source_junction": "1",
                "target_junction": "2",
                "relationship_strength": "0.5",
                "absolute_correlation": "0.5",
                "selected_lag": "1",
            },
            {
                "timestamp": "t2",
                "source_junction": "1",
                "target_junction": "2",
                "relationship_strength": "0.5",
                "absolute_correlation": "0.5",
                "selected_lag": "1",
            },
            {
                "timestamp": "t1",
                "source_junction": "1",
                "target_junction": "3",
                "relationship_strength": "0.8",
                "absolute_correlation": "0.8",
                "selected_lag": "24",
            },
            {
                "timestamp": "t2",
                "source_junction": "1",
                "target_junction": "3",
                "relationship_strength": "0.4",
                "absolute_correlation": "0.4",
                "selected_lag": "1",
            },
        ]
        summary = relationship_summary(rows, ["t1", "t2", "t3"])
        counts = {
            item["timestamp"]: item["relationship_count"]
            for item in summary["relationship_count_per_timestamp"]
        }
        self.assertEqual(counts, {"t1": 2, "t2": 2, "t3": 0})
        self.assertEqual(summary["strength_observation_count"], 4)
        self.assertAlmostEqual(summary["mean_relationship_strength"], 0.55)
        strengths = np.array([0.5, 0.5, 0.8, 0.4])
        self.assertAlmostEqual(
            summary["relationship_strength_standard_deviation"],
            float(strengths.std(ddof=0)),
        )
        self.assertNotEqual(summary["mean_relationship_strength"], (0.5 + 0.5 + 0.8 + 0.4 + 0.0) / 5)
        frequency = {item["selected_lag"]: item for item in summary["selected_lag_frequency"]}
        self.assertEqual(frequency[1]["count"], 3)
        self.assertAlmostEqual(frequency[1]["percentage"], 75.0)
        self.assertEqual(frequency[24]["count"], 1)
        self.assertAlmostEqual(frequency[24]["percentage"], 25.0)
        self.assertEqual(summary["lag_change_count"], 1)
        self.assertEqual(summary["lag_unchanged_count"], 1)
        self.assertEqual(summary["lag_changes"][0]["source_junction"], "1")
        self.assertEqual(summary["lag_changes"][0]["target_junction"], "3")
        self.assertEqual(_pair_status([1, 1, None]), "unchanged")
        self.assertEqual(_pair_status([24, 1]), "changed")
        self.assertEqual(_pair_status([None, None]), "absent")

    def test_invalid_relationship_rows_do_not_become_zero_correlation(self) -> None:
        rows = [
            {
                "timestamp": "",
                "source_junction": "1",
                "target_junction": "2",
                "relationship_strength": "0.5",
                "selected_lag": "1",
            },
            {
                "timestamp": "t1",
                "source_junction": "",
                "target_junction": "2",
                "relationship_strength": "nope",
                "selected_lag": "x",
            },
            {
                "timestamp": "t1",
                "source_junction": "1",
                "target_junction": "2",
                "relationship_strength": "",
                "absolute_correlation": "inf",
                "selected_lag": "1.5",
            },
        ]
        summary = relationship_summary(rows, [])
        self.assertEqual(summary["strength_observation_count"], 0)
        self.assertIsNone(summary["mean_relationship_strength"])
        self.assertIsNone(summary["relationship_strength_standard_deviation"])
        self.assertEqual(summary["selected_lag_frequency"], [])
        self.assertEqual(summary["lag_change_count"], 0)
        self.assertEqual(summary["relationship_count_per_timestamp"][0]["relationship_count"], 1)
        self.assertEqual(relationship_summary(None, None)["strength_observation_count"], 0)
        self.assertEqual(relationship_summary([], [])["lag_change_count"], 0)

    def test_single_strength_has_no_standard_deviation(self) -> None:
        rows = [
            {
                "timestamp": "t1",
                "source_junction": "2",
                "target_junction": "1",
                "relationship_strength": "0.25",
                "selected_lag": "3",
            }
        ]
        summary = relationship_summary(rows, ["t1"])
        self.assertAlmostEqual(summary["mean_relationship_strength"], 0.25)
        self.assertIsNone(summary["relationship_strength_standard_deviation"])
        self.assertEqual(summary["lag_change_count"], 0)
        self.assertEqual(summary["lag_unchanged_count"], 1)

    def test_real_experiment_tables_match_the_summary_rules(self) -> None:
        if not REAL_EXPERIMENT.is_dir():
            self.skipTest("preserved experiment directory is not present")
        junctions = _read_csv(REAL_EXPERIMENT / "junction_results.csv")
        relationships = _read_csv(REAL_EXPERIMENT / "relationship_results.csv")
        before = (REAL_EXPERIMENT / "report.md").read_bytes()
        statistics = build_experiment_statistics(junctions, relationships)
        self.assertEqual((REAL_EXPERIMENT / "report.md").read_bytes(), before)
        self.assertFalse((REAL_EXPERIMENT / "experiment_statistics.json").exists())
        prediction = statistics["prediction"]
        historical = np.array([float(row["historical_traffic"]) for row in junctions])
        predicted = np.array([float(row["predicted_traffic"]) for row in junctions])
        expected = regression_metrics(historical, predicted)
        self.assertEqual(prediction["observation_count"], 12)
        self.assertAlmostEqual(prediction["overall_mae"], expected["MAE"])
        self.assertAlmostEqual(prediction["overall_rmse"], expected["RMSE"])
        maximum = prediction["maximum_absolute_error"]
        self.assertEqual(maximum["junction_id"], "3")
        self.assertEqual(maximum["timestamp"], "2017-06-20T10:00:00")
        signed = {
            item["junction_id"]: item["mean_signed_error"] for item in prediction["per_junction"]
        }
        for junction_id, value in signed.items():
            errors = [
                float(row["predicted_traffic"]) - float(row["historical_traffic"])
                for row in junctions
                if row["junction_id"] == junction_id
            ]
            self.assertAlmostEqual(value, sum(errors) / len(errors))
        relationship_stats = statistics["relationships"]
        counts = {
            item["timestamp"]: item["relationship_count"]
            for item in relationship_stats["relationship_count_per_timestamp"]
        }
        self.assertEqual(
            counts,
            {
                "2017-06-15T10:00:00": 12,
                "2017-06-20T10:00:00": 12,
                "2017-06-25T10:00:00": 12,
            },
        )
        strengths = np.array([float(row["relationship_strength"]) for row in relationships])
        self.assertAlmostEqual(relationship_stats["mean_relationship_strength"], float(strengths.mean()))
        self.assertAlmostEqual(
            relationship_stats["relationship_strength_standard_deviation"],
            float(strengths.std(ddof=0)),
        )
        frequency = {
            item["selected_lag"]: item for item in relationship_stats["selected_lag_frequency"]
        }
        self.assertEqual(frequency[1]["count"], 29)
        self.assertAlmostEqual(frequency[1]["percentage"], 100.0 * 29 / 36)
        self.assertEqual(frequency[24]["count"], 7)
        self.assertAlmostEqual(frequency[24]["percentage"], 100.0 * 7 / 36)
        changed = {
            (item["source_junction"], item["target_junction"])
            for item in relationship_stats["lag_changes"]
        }
        self.assertEqual(relationship_stats["lag_change_count"], 4)
        self.assertEqual(changed, {("1", "3"), ("1", "4"), ("2", "4"), ("3", "4")})
        self.assertEqual(len(strengths), 36)


if __name__ == "__main__":
    unittest.main()
