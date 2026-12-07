"""Batch runner tests. The neural network is not loaded except where a real input error is required."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import math
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.config import (
    SPATIAL_FEATURE_CONFIG_PATH,
    SPATIAL_FEATURE_SCALER_PATH,
    SPATIAL_GRU_MODEL_PATH,
    SPATIAL_TARGET_SCALER_PATH,
)
from ml.simulation.batch import ExperimentDirectoryError, run_batch
from ml.simulation.cli import main
from ml.simulation.experiment_statistics import build_experiment_statistics, format_stat
from ml.simulation.export import repo_root
from ml.simulation.models import (
    JunctionInfluence,
    JunctionRelationship,
    JunctionSimulationState,
    SimulationMetadata,
    TrafficInfluenceResult,
    TrafficNetworkSimulation,
)
from ml.simulation.traffic_influence import INFLUENCE_METADATA

ARTIFACTS = (
    SPATIAL_GRU_MODEL_PATH,
    SPATIAL_FEATURE_SCALER_PATH,
    SPATIAL_TARGET_SCALER_PATH,
    SPATIAL_FEATURE_CONFIG_PATH,
)
EXISTING_RUN = repo_root() / "results" / "simulation_runs" / "2017-06-15_10-00" / "simulation.json"
PRESERVED_EXPERIMENT = repo_root() / "results" / "simulation_experiments" / "batch_20261207_115552"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _relationship(
    stamp: str,
    source: int,
    target: int,
    lag: int,
    correlation: float,
) -> JunctionRelationship:
    timestamp = pd.Timestamp(stamp)
    return JunctionRelationship(
        source_junction=source,
        target_junction=target,
        lag_hours=lag,
        correlation=correlation,
        absolute_correlation=abs(correlation),
        paired_observations=100,
        window_start=timestamp - pd.Timedelta(hours=167),
        window_end=timestamp,
    )


def _fixture(
    stamp: str,
    *,
    lag: int = 24,
    correlation: float = 0.8,
    predicted_override: dict[int, float] | None = None,
    historical_override: dict[int, float | None] | None = None,
    relationships: tuple[JunctionRelationship, ...] | None = None,
) -> TrafficNetworkSimulation:
    timestamp = pd.Timestamp(stamp)
    window_start = timestamp - pd.Timedelta(hours=167)
    predicted = {junction: 10.0 + junction for junction in (1, 2, 3, 4)}
    historical: dict[int, float | None] = {junction: 9.0 + junction for junction in (1, 2, 3, 4)}
    if predicted_override:
        predicted.update(predicted_override)
    if historical_override:
        historical.update(historical_override)
    junctions = tuple(
        JunctionSimulationState(
            junction_id=junction,
            predicted_traffic=predicted[junction],
            historical_traffic=historical[junction],
            incoming_influence=1.5 * junction,
            valid_source_count=1,
        )
        for junction in (1, 2, 3, 4)
    )
    influences = tuple(
        JunctionInfluence(
            junction_id=junction,
            incoming_influence=1.5 * junction,
            valid_source_count=1,
            contributions=(),
        )
        for junction in (1, 2, 3, 4)
    )
    relationship = _relationship(stamp, 1, 3, lag, correlation)
    return TrafficNetworkSimulation(
        timestamp=timestamp,
        junctions=junctions,
        relationships=(relationship,) if relationships is None else relationships,
        influence_result=TrafficInfluenceResult(
            simulation_timestamp=timestamp,
            junction_influences=influences,
            excluded_contributions=(),
            metadata=INFLUENCE_METADATA,
        ),
        metadata=SimulationMetadata(
            historical_simulation=True,
            model="Spatial_GRU",
            features=53,
            lookback=168,
            relationship_method="lagged_pearson",
            supported_lags=(1, 2, 3, 24, 168),
            window_start=window_start,
            window_end=timestamp,
            influence_score_kind="influence_index",
            dataset_end="2017-06-30 23:00:00",
        ),
    )


class BatchSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hashes_before = {path: _sha256(path) for path in ARTIFACTS}
        cls.existing_run_hash = _sha256(EXISTING_RUN) if EXISTING_RUN.is_file() else None
        preserved = (
            PRESERVED_EXPERIMENT / "report.md",
            PRESERVED_EXPERIMENT / "experiment_summary.json",
            PRESERVED_EXPERIMENT / "junction_results.csv",
            PRESERVED_EXPERIMENT / "relationship_results.csv",
        )
        cls.preserved_hashes = {path: _sha256(path) for path in preserved if path.is_file()}

    def test_protected_artifacts_and_existing_run_are_unchanged(self) -> None:
        for path, digest in self.hashes_before.items():
            self.assertEqual(_sha256(path), digest)
        if self.existing_run_hash is not None:
            self.assertEqual(_sha256(EXISTING_RUN), self.existing_run_hash)
        for path, digest in self.preserved_hashes.items():
            self.assertEqual(_sha256(path), digest)

    def test_successful_batch_writes_tables_plots_and_matching_values(self) -> None:
        first = _fixture("2017-06-15 10:00:00", lag=24, correlation=0.8)
        second = _fixture("2017-06-25 10:00:00", lag=1, correlation=-0.4)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "batch-ok"
            with patch("ml.simulation.batch.run_simulation", side_effect=[first, second]):
                outcome = run_batch(
                    ["2017-06-15T10:00", "2017-06-25T10:00"],
                    directory,
                )
            self.assertTrue(outcome.ok)
            summary = json.loads((directory / "experiment_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["successful_runs"], 2)
            self.assertEqual(summary["failed_runs"], 0)
            self.assertEqual(summary["model"], "Spatial_GRU")
            self.assertEqual(summary["features"], 53)
            self.assertEqual(summary["lookback"], 168)
            self.assertEqual(summary["relationship_method"], "lagged_pearson")
            self.assertEqual(summary["supported_lags"], [1, 2, 3, 24, 168])
            with (directory / "junction_results.csv").open(encoding="utf-8", newline="") as handle:
                junctions = list(csv.DictReader(handle))
            with (directory / "relationship_results.csv").open(encoding="utf-8", newline="") as handle:
                relationships = list(csv.DictReader(handle))
            with (directory / "influence_results.csv").open(encoding="utf-8", newline="") as handle:
                influences = list(csv.DictReader(handle))
            self.assertEqual(len(junctions), 8)
            self.assertEqual(junctions[0]["timestamp"], "2017-06-15T10:00:00")
            self.assertEqual(junctions[0]["junction_id"], "1")
            self.assertEqual(junctions[0]["predicted_traffic"], "11")
            self.assertEqual(junctions[0]["historical_traffic"], "10")
            self.assertEqual(junctions[0]["prediction_error"], "1")
            self.assertEqual(junctions[0]["absolute_prediction_error"], "1")
            self.assertEqual(influences[0]["incoming_influence"], junctions[0]["incoming_influence"])
            self.assertEqual(relationships[0]["selected_lag"], "24")
            self.assertEqual(relationships[0]["relationship_strength"], relationships[0]["absolute_correlation"])
            self.assertEqual(relationships[1]["correlation"], "-0.4")
            self.assertEqual(relationships[1]["selected_lag"], "1")
            simulation_json = json.loads(
                (directory / "runs" / "2017-06-15_10-00" / "simulation.json").read_text(encoding="utf-8")
            )
            self.assertEqual(simulation_json["junctions"][0]["prediction_error"], 1.0)
            self.assertTrue((directory / "runs" / "2017-06-25_10-00" / "junction_summary.csv").is_file())
            plots = directory / "plots"
            for name in (
                "historical_vs_predicted.png",
                "prediction_error_trend.png",
                "influence_over_time.png",
                "relationship_strength_over_time.png",
                "relationship_strength_heatmap.png",
                "selected_lag_distribution.png",
                "relationship_stability.png",
                "network_2017-06-15_10-00.png",
                "network_2017-06-25_10-00.png",
            ):
                path = plots / name
                self.assertTrue(path.is_file(), msg=name)
                self.assertGreater(path.stat().st_size, 0)
            manifest = (plots / "figure_labels.txt").read_text(encoding="utf-8")
            self.assertIn("Vehicles", manifest)
            self.assertIn("Influence index", manifest)
            self.assertIn("Absolute Pearson correlation", manifest)
            self.assertIn("Predicted minus historical (vehicles)", manifest)
            self.assertIn("ylim=0.0,1.0", manifest)
            self.assertIn("absent_is_not_zero", manifest)
            self.assertIn("strength_absent_is_not_zero", manifest)
            self.assertIn("Lag unchanged", manifest)
            self.assertIn("Lag changed", manifest)
            self.assertIn("1 -> 3: Lag changed", manifest)
            statistics = build_experiment_statistics(junctions, relationships)
            saved_statistics = json.loads(
                (directory / "experiment_statistics.json").read_text(encoding="utf-8")
            )
            self.assertAlmostEqual(statistics["prediction"]["overall_mae"], 1.0)
            self.assertAlmostEqual(statistics["prediction"]["overall_rmse"], 1.0)
            self.assertEqual(statistics["relationships"]["lag_change_count"], 1)
            self.assertAlmostEqual(saved_statistics["prediction"]["overall_mae"], 1.0)
            report = (directory / "report.md").read_text(encoding="utf-8")
            self.assertIn("predicted 11", report)
            self.assertIn("Selected lag changed for 1 -> 3", report)
            self.assertIn("not the project's held-out RMSE", report)
            self.assertIn(f"Overall MAE: {format_stat(statistics['prediction']['overall_mae'])}", report)
            self.assertIn(f"Overall RMSE: {format_stat(statistics['prediction']['overall_rmse'])}", report)
            self.assertIn("mean signed error 1", report)
            self.assertIn("Relationship lag-change count: 1", report)
            self.assertIn("do not establish long-term relationship stability or model generalization", report)

    def test_partial_failure_keeps_the_successful_run(self) -> None:
        first = _fixture("2017-06-15 10:00:00")
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "batch-partial"
            with patch(
                "ml.simulation.batch.run_simulation",
                side_effect=[first, RuntimeError("Spatial GRU prediction failed for junction 1.")],
            ):
                outcome = run_batch(
                    ["2017-06-15T10:00", "2017-06-20T10:00"],
                    directory,
                )
            self.assertFalse(outcome.ok)
            self.assertTrue((directory / "runs" / "2017-06-15_10-00" / "simulation.json").is_file())
            self.assertFalse((directory / "runs" / "2017-06-20_10-00").exists())
            with (directory / "run_status.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["status"], "success")
            self.assertEqual(rows[1]["status"], "failed")
            self.assertIn("prediction failed", rows[1]["message"])
            summary = json.loads((directory / "experiment_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "partial")
            self.assertEqual(summary["successful_runs"], 1)
            self.assertEqual(summary["failed_runs"], 1)

    def test_all_failed_batch_writes_status_without_junction_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "batch-failed"
            outcome = run_batch(["not-a-datetime", "2017-07-01T10:00"], directory)
            self.assertFalse(outcome.ok)
            summary = json.loads((directory / "experiment_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "failed")
            self.assertIsNone(summary["model"])
            self.assertEqual(summary["failed_runs"], 2)
            with (directory / "junction_results.csv").open(encoding="utf-8", newline="") as handle:
                self.assertEqual(list(csv.DictReader(handle)), [])
            with (directory / "run_status.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["message"], "Invalid datetime.")
            self.assertIn("2017-06-30 23:00", rows[1]["message"])
            report = (directory / "report.md").read_text(encoding="utf-8")
            self.assertIn("pending", report)

    def test_existing_directory_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "already"
            directory.mkdir()
            marker = directory / "marker.txt"
            marker.write_text("keep", encoding="utf-8")
            with patch("ml.simulation.batch.run_simulation") as simulation:
                with self.assertRaises(ExperimentDirectoryError):
                    run_batch(["2017-06-15T10:00"], directory)
            simulation.assert_not_called()
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
            self.assertFalse((directory / "experiment_summary.json").exists())

    def test_duplicate_timestamp_does_not_replace_the_first_run(self) -> None:
        first = _fixture("2017-06-15 10:00:00", correlation=0.8)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "batch-duplicate"
            with patch("ml.simulation.batch.run_simulation", return_value=first) as simulation:
                outcome = run_batch(
                    ["2017-06-15T10:00", "2017-06-15 10:00:00"],
                    directory,
                )
            self.assertEqual(simulation.call_count, 1)
            self.assertEqual(outcome.statuses[0].status, "success")
            self.assertEqual(outcome.statuses[1].status, "failed")
            self.assertIn("Duplicate timestamp", outcome.statuses[1].message)
            saved = json.loads(
                (directory / "runs" / "2017-06-15_10-00" / "simulation.json").read_text(encoding="utf-8")
            )
            self.assertAlmostEqual(saved["relationships"][0]["correlation"], 0.8)

    def test_non_finite_prediction_is_not_written_as_nan(self) -> None:
        result = _fixture("2017-06-15 10:00:00", predicted_override={2: math.inf})
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "batch-inf"
            with patch("ml.simulation.batch.run_simulation", return_value=result):
                run_batch(["2017-06-15T10:00"], directory)
            text = (directory / "junction_results.csv").read_text(encoding="utf-8")
            self.assertNotIn("NaN", text)
            self.assertNotIn("Infinity", text)
            with (directory / "junction_results.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[1]["junction_id"], "2")
            self.assertEqual(rows[1]["predicted_traffic"], "")
            self.assertEqual(rows[1]["prediction_error"], "")
            payload = json.loads(
                (directory / "runs" / "2017-06-15_10-00" / "simulation.json").read_text(encoding="utf-8")
            )
            self.assertIsNone(payload["junctions"][1]["predicted_traffic"])

    def test_missing_historical_observation_leaves_error_blank(self) -> None:
        result = _fixture("2017-06-15 10:00:00", historical_override={4: None})
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "batch-missing"
            with patch("ml.simulation.batch.run_simulation", return_value=result):
                run_batch(["2017-06-15T10:00"], directory)
            with (directory / "junction_results.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[3]["historical_traffic"], "")
            self.assertEqual(rows[3]["prediction_error"], "")

    def test_stability_labels_follow_observed_lags_and_keep_absences(self) -> None:
        first = _fixture(
            "2017-06-15 10:00:00",
            relationships=(
                _relationship("2017-06-15 10:00:00", 1, 2, 1, 0.9),
                _relationship("2017-06-15 10:00:00", 1, 3, 24, 0.8),
                _relationship("2017-06-15 10:00:00", 2, 4, 1, 0.5),
            ),
        )
        second = _fixture(
            "2017-06-25 10:00:00",
            relationships=(
                _relationship("2017-06-25 10:00:00", 1, 2, 1, 0.7),
                _relationship("2017-06-25 10:00:00", 1, 3, 1, 0.4),
            ),
        )
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "batch-stability"
            with patch("ml.simulation.batch.run_simulation", side_effect=[first, second]):
                run_batch(["2017-06-15T10:00", "2017-06-25T10:00"], directory)
            manifest = (directory / "plots" / "figure_labels.txt").read_text(encoding="utf-8")
            self.assertIn("1 -> 2: Lag unchanged", manifest)
            self.assertIn("1 -> 3: Lag changed", manifest)
            self.assertIn("2 -> 4: Lag unchanged", manifest)
            self.assertIn("4 -> 1: Absent", manifest)
            self.assertIn("absent_is_not_zero", manifest)
            with (directory / "relationship_results.csv").open(encoding="utf-8", newline="") as handle:
                relationships = list(csv.DictReader(handle))
            statistics = json.loads(
                (directory / "experiment_statistics.json").read_text(encoding="utf-8")
            )
            strengths = [
                float(row["relationship_strength"])
                for row in relationships
                if row["relationship_strength"]
            ]
            self.assertAlmostEqual(
                statistics["relationships"]["mean_relationship_strength"],
                sum(strengths) / len(strengths),
            )
            self.assertNotIn(0.0, strengths)
            counts = {
                item["timestamp"]: item["relationship_count"]
                for item in statistics["relationships"]["relationship_count_per_timestamp"]
            }
            self.assertEqual(counts["2017-06-15T10:00:00"], 3)
            self.assertEqual(counts["2017-06-25T10:00:00"], 2)
            self.assertEqual(statistics["relationships"]["lag_change_count"], 1)

    def test_preserved_experiment_directory_is_not_overwritten(self) -> None:
        if not PRESERVED_EXPERIMENT.is_dir():
            self.skipTest("preserved experiment directory is not present")
        before = _sha256(PRESERVED_EXPERIMENT / "report.md")
        with patch("ml.simulation.batch.run_simulation") as simulation:
            with self.assertRaises(ExperimentDirectoryError):
                run_batch(["2017-06-15T10:00"], PRESERVED_EXPERIMENT)
        simulation.assert_not_called()
        self.assertEqual(_sha256(PRESERVED_EXPERIMENT / "report.md"), before)
        self.assertFalse((PRESERVED_EXPERIMENT / "experiment_statistics.json").exists())

    def test_cli_refuses_an_existing_batch_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "cli-exists"
            directory.mkdir()
            stderr = StringIO()
            with contextlib.redirect_stderr(stderr):
                code = main(
                    ["batch", "--datetimes", "2017-06-15T10:00", "--output-dir", str(directory)]
                )
            self.assertIn("Refusing to overwrite", stderr.getvalue())
            self.assertEqual(code, 1)
            self.assertFalse((directory / "experiment_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
