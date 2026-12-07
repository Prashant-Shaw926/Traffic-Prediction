"""CLI, export, and plot tests. The neural network is not loaded."""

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
from backend.utils.responses import ApiError
from ml.simulation.cli import main
from ml.simulation.export import (
    default_run_directory,
    export_simulation,
    prediction_error,
    simulation_payload,
)
from ml.simulation.models import (
    JunctionInfluence,
    JunctionRelationship,
    JunctionSimulationState,
    SimulationMetadata,
    TrafficInfluenceResult,
    TrafficNetworkSimulation,
)
from ml.simulation.traffic_influence import INFLUENCE_METADATA
from ml.simulation.visualization import save_plots

STAMP = pd.Timestamp("2017-06-15 10:00:00")
WINDOW_START = STAMP - pd.Timedelta(hours=167)
ARTIFACTS = (
    SPATIAL_GRU_MODEL_PATH,
    SPATIAL_FEATURE_SCALER_PATH,
    SPATIAL_TARGET_SCALER_PATH,
    SPATIAL_FEATURE_CONFIG_PATH,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _relationships(stamp: pd.Timestamp) -> tuple[JunctionRelationship, ...]:
    return (
        JunctionRelationship(
            source_junction=1,
            target_junction=3,
            lag_hours=24,
            correlation=0.8,
            absolute_correlation=0.8,
            paired_observations=100,
            window_start=WINDOW_START,
            window_end=stamp,
        ),
        JunctionRelationship(
            source_junction=2,
            target_junction=1,
            lag_hours=1,
            correlation=-0.4,
            absolute_correlation=0.4,
            paired_observations=80,
            window_start=WINDOW_START,
            window_end=stamp,
        ),
    )


def _fixture(
    *,
    historical: dict[int, float | None] | None = None,
    predicted: dict[int, float] | None = None,
    influence: dict[int, float | None] | None = None,
    relationships: tuple[JunctionRelationship, ...] | None = None,
    historical_simulation: bool = True,
) -> TrafficNetworkSimulation:
    historical_values: dict[int, float | None] = {1: 10.0, 2: 11.0, 3: 12.0, 4: 13.0}
    predicted_values = {1: 11.0, 2: 12.0, 3: 13.0, 4: 14.0}
    influence_values: dict[int, float | None] = {1: 1.5, 2: 3.0, 3: 4.5, 4: 6.0}
    if historical is not None:
        historical_values.update(historical)
    if predicted is not None:
        predicted_values.update(predicted)
    if influence is not None:
        influence_values.update(influence)
    if relationships is None:
        relationships = _relationships(STAMP)
    junctions = tuple(
        JunctionSimulationState(
            junction_id=junction,
            predicted_traffic=predicted_values[junction],
            historical_traffic=historical_values[junction],
            incoming_influence=influence_values[junction],
            valid_source_count=0 if influence_values[junction] is None else 1,
        )
        for junction in (1, 2, 3, 4)
    )
    influences = tuple(
        JunctionInfluence(
            junction_id=junction,
            incoming_influence=influence_values[junction],
            valid_source_count=0 if influence_values[junction] is None else 1,
            contributions=(),
        )
        for junction in (1, 2, 3, 4)
    )
    metadata = SimulationMetadata(
        historical_simulation=historical_simulation,
        model="Spatial_GRU",
        features=53,
        lookback=168,
        relationship_method="lagged_pearson",
        supported_lags=(1, 2, 3, 24, 168),
        window_start=WINDOW_START,
        window_end=STAMP,
        influence_score_kind="influence_index",
        dataset_end="2017-06-30 23:00:00",
    )
    return TrafficNetworkSimulation(
        timestamp=STAMP,
        junctions=junctions,
        relationships=relationships,
        influence_result=TrafficInfluenceResult(
            simulation_timestamp=STAMP,
            junction_influences=influences,
            excluded_contributions=(),
            metadata=INFLUENCE_METADATA,
        ),
        metadata=metadata,
    )


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = StringIO()
    stderr = StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class CliExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hashes_before = {path: _sha256(path) for path in ARTIFACTS}

    @classmethod
    def tearDownClass(cls) -> None:
        for path, digest in cls.hashes_before.items():
            current = _sha256(path)
            if current != digest:
                raise AssertionError(f"Artifact changed during CLI export tests: {path}")

    def test_spatial_artifacts_are_unchanged(self) -> None:
        for path, digest in self.hashes_before.items():
            self.assertTrue(path.is_file(), msg=str(path))
            self.assertEqual(_sha256(path), digest)

    def test_valid_timestamp_prints_fixture_results(self) -> None:
        with patch("ml.simulation.cli.run_simulation", return_value=_fixture()):
            code, stdout, stderr = _run_cli(["simulate", "--datetime", "2017-06-15T10:00"])
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertIn("Requested timestamp: 2017-06-15 10:00:00", stdout)
        self.assertIn("Observed dataset range:", stdout)
        self.assertIn("Configured dataset end: 2017-06-30 23:00:00", stdout)
        self.assertIn("Model: Spatial_GRU", stdout)
        self.assertIn("Features: 53", stdout)
        self.assertIn("Lookback: 168", stdout)
        self.assertIn("Relationship discovery: lagged_pearson", stdout)
        self.assertIn("Supported lags: 1, 2, 3, 24, 168", stdout)
        self.assertIn("status: ok", stdout)
        self.assertIn("junctions: 1, 2, 3, 4", stdout)
        self.assertRegex(stdout, r"1\s+11\.0000\s+10\.0000")
        self.assertRegex(stdout, r"4\s+14\.0000\s+13\.0000")
        self.assertRegex(stdout, r"1\s+3\s+0\.8000\s+24\s+0\.8000")
        self.assertRegex(stdout, r"2\s+1\s+-0\.4000\s+1\s+0\.4000")

    def test_default_command_does_not_export(self) -> None:
        with (
            patch("ml.simulation.cli.run_simulation", return_value=_fixture()),
            patch("ml.simulation.cli.export_simulation") as export,
        ):
            code, _stdout, _stderr = _run_cli(["simulate", "--datetime", "2017-06-15T10:00"])
        self.assertEqual(code, 0)
        export.assert_not_called()

    def test_invalid_timestamp_exits_before_prediction(self) -> None:
        code, _stdout, stderr = _run_cli(["simulate", "--datetime", "not-a-datetime"])
        self.assertEqual(code, 2)
        self.assertIn("Invalid datetime.", stderr)

    def test_non_hourly_timestamp_is_rejected(self) -> None:
        code, _stdout, stderr = _run_cli(["simulate", "--datetime", "2017-06-15T10:30"])
        self.assertEqual(code, 2)
        self.assertIn("Datetime must be aligned to a full hour.", stderr)

    def test_timestamp_after_dataset_end_is_rejected(self) -> None:
        code, _stdout, stderr = _run_cli(["simulate", "--datetime", "2017-07-01T10:00"])
        self.assertEqual(code, 2)
        self.assertIn("2017-06-30 23:00", stderr)

    def test_missing_model_artifact_exits_without_replacing_files(self) -> None:
        with (
            patch("ml.simulation.simulation_engine.spatial_model_loaded", return_value=False),
            patch(
                "ml.simulation.simulation_engine.load_spatial_artifacts",
                side_effect=FileNotFoundError("Spatial GRU model not found: missing"),
            ),
        ):
            code, _stdout, stderr = _run_cli(["simulate", "--datetime", "2017-06-15T10:00"])
        self.assertEqual(code, 3)
        self.assertIn("Spatial GRU model not found", stderr)
        for path, digest in self.hashes_before.items():
            self.assertEqual(_sha256(path), digest)

    def test_prediction_runtime_error_exits(self) -> None:
        with patch(
            "ml.simulation.cli.run_simulation",
            side_effect=RuntimeError("Spatial GRU prediction failed for junction 1."),
        ):
            code, _stdout, stderr = _run_cli(["simulate", "--datetime", "2017-06-15T10:00"])
        self.assertEqual(code, 4)
        self.assertIn("Spatial GRU prediction failed for junction 1.", stderr)

    def test_prediction_api_error_exits(self) -> None:
        with patch(
            "ml.simulation.cli.run_simulation",
            side_effect=ApiError("Prediction failed.", 500),
        ):
            code, _stdout, stderr = _run_cli(["simulate", "--datetime", "2017-06-15T10:00"])
        self.assertEqual(code, 4)
        self.assertIn("Prediction failed.", stderr)

    def test_non_finite_prediction_fails_validation(self) -> None:
        result = _fixture(predicted={2: math.inf})
        with patch("ml.simulation.cli.run_simulation", return_value=result):
            code, stdout, _stderr = _run_cli(["simulate", "--datetime", "2017-06-15T10:00"])
        self.assertEqual(code, 1)
        self.assertIn("status: failed", stdout)
        self.assertIn("junction 2 is not finite", stdout)

    def test_output_directory_is_created_with_exports_and_plots(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "nested" / "run"
            self.assertFalse(directory.exists())
            with patch("ml.simulation.cli.run_simulation", return_value=_fixture()):
                code, stdout, stderr = _run_cli(
                    [
                        "simulate",
                        "--datetime",
                        "2017-06-15T10:00",
                        "--output-dir",
                        str(directory),
                    ]
                )
            self.assertEqual(code, 0, msg=stderr)
            self.assertTrue((directory / "simulation.json").is_file())
            self.assertTrue((directory / "junction_summary.csv").is_file())
            self.assertTrue((directory / "relationships.csv").is_file())
            plots = directory / "plots"
            for name in (
                "actual_vs_predicted.png",
                "relationship_network.png",
                "relationship_strength.png",
                "incoming_influence.png",
                "junction_traffic_comparison.png",
            ):
                path = plots / name
                self.assertTrue(path.is_file(), msg=name)
                self.assertGreater(path.stat().st_size, 0)
            self.assertFalse((plots / "notes.txt").exists())
            self.assertIn("Exports", stdout)

    def test_export_json_flag_writes_only_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "json-only"
            with (
                patch("ml.simulation.cli.run_simulation", return_value=_fixture()),
                patch("ml.simulation.cli.default_run_directory", return_value=directory),
            ):
                code, _stdout, stderr = _run_cli(
                    ["simulate", "--datetime", "2017-06-15T10:00", "--export-json"]
                )
            self.assertEqual(code, 0, msg=stderr)
            self.assertTrue((directory / "simulation.json").is_file())
            self.assertFalse((directory / "junction_summary.csv").exists())
            self.assertFalse((directory / "plots").exists())

    def test_no_plots_skips_figures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "tables"
            with patch("ml.simulation.cli.run_simulation", return_value=_fixture()):
                code, _stdout, stderr = _run_cli(
                    [
                        "simulate",
                        "--datetime",
                        "2017-06-15T10:00",
                        "--output-dir",
                        str(directory),
                        "--no-plots",
                    ]
                )
            self.assertEqual(code, 0, msg=stderr)
            self.assertTrue((directory / "simulation.json").is_file())
            self.assertFalse((directory / "plots").exists())

    def test_default_run_directory_name(self) -> None:
        path = default_run_directory(STAMP)
        self.assertEqual(path.name, "2017-06-15_10-00")
        self.assertEqual(path.parent.name, "simulation_runs")

    def test_missing_historical_observation_exports_null_error(self) -> None:
        result = _fixture(historical={4: None})
        self.assertIsNone(prediction_error(14.0, None))
        with tempfile.TemporaryDirectory() as temporary:
            exported = export_simulation(
                result,
                Path(temporary),
                write_json=True,
                write_csv=True,
                write_plots=False,
            )
            payload = json.loads(exported.simulation_json.read_text(encoding="utf-8"))
            junction = next(item for item in payload["junctions"] if item["junction_id"] == 4)
            self.assertIsNone(junction["historical_traffic"])
            self.assertIsNone(junction["prediction_error"])
            with exported.junction_summary_csv.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["junction_id"] for row in rows], ["1", "2", "3", "4"])
            self.assertEqual(rows[3]["historical_traffic"], "")
            self.assertEqual(rows[3]["prediction_error"], "")
            self.assertEqual(rows[0]["prediction_error"], "1")

    def test_relationship_and_junction_csv_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            exported = export_simulation(
                _fixture(),
                Path(temporary),
                write_json=True,
                write_csv=True,
                write_plots=False,
            )
            with exported.relationships_csv.open(encoding="utf-8", newline="") as handle:
                relationships = list(csv.DictReader(handle))
            self.assertEqual(
                list(relationships[0].keys()),
                [
                    "source_junction",
                    "target_junction",
                    "correlation",
                    "selected_lag",
                    "relationship_strength",
                    "paired_observations",
                    "window_start",
                    "window_end",
                ],
            )
            self.assertEqual(relationships[0]["source_junction"], "1")
            self.assertEqual(relationships[0]["target_junction"], "3")
            self.assertEqual(relationships[0]["selected_lag"], "24")
            self.assertAlmostEqual(float(relationships[0]["correlation"]), 0.8)
            self.assertAlmostEqual(float(relationships[0]["relationship_strength"]), 0.8)
            self.assertEqual(relationships[1]["source_junction"], "2")
            self.assertAlmostEqual(float(relationships[1]["correlation"]), -0.4)
            self.assertEqual(relationships[0]["window_end"], "2017-06-15T10:00:00")
            with exported.junction_summary_csv.open(encoding="utf-8", newline="") as handle:
                junctions = list(csv.DictReader(handle))
            self.assertEqual([row["junction_id"] for row in junctions], ["1", "2", "3", "4"])
            self.assertEqual(junctions[0]["timestamp"], "2017-06-15T10:00:00")
            self.assertAlmostEqual(float(junctions[1]["predicted_traffic"]), 12.0)
            self.assertAlmostEqual(float(junctions[1]["historical_traffic"]), 11.0)
            self.assertAlmostEqual(float(junctions[1]["prediction_error"]), 1.0)

    def test_json_is_finite_and_includes_influence_metadata(self) -> None:
        result = _fixture(predicted={2: math.inf}, influence={3: math.nan})
        payload = simulation_payload(result)
        text = json.dumps(payload, allow_nan=False)
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)
        loaded = json.loads(text)
        by_id = {item["junction_id"]: item for item in loaded["junctions"]}
        self.assertIsNone(by_id[2]["predicted_traffic"])
        self.assertIsNone(by_id[2]["prediction_error"])
        self.assertIsNone(by_id[3]["incoming_influence"])
        self.assertEqual(loaded["metadata"]["model"], "Spatial_GRU")
        self.assertEqual(loaded["metadata"]["relationship_method"], "lagged_pearson")
        self.assertEqual(loaded["influence_result"]["metadata"]["score_kind"], "influence_index")
        self.assertIn("absolute_correlation", loaded["influence_result"]["metadata"]["formula"])
        self.assertEqual(loaded["relationships"][0]["lag_hours"], 24)
        self.assertAlmostEqual(loaded["relationships"][1]["correlation"], -0.4)

    def test_plot_generation_and_skipped_network(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            plots = Path(temporary) / "plots"
            notes = save_plots(_fixture(relationships=()), plots)
            self.assertTrue((plots / "actual_vs_predicted.png").is_file())
            self.assertTrue((plots / "junction_traffic_comparison.png").is_file())
            self.assertTrue((plots / "incoming_influence.png").is_file())
            self.assertFalse((plots / "relationship_network.png").exists())
            self.assertFalse((plots / "relationship_strength.png").exists())
            self.assertTrue(any("relationship_network.png" in note for note in notes))
            self.assertTrue(any("relationship_strength.png" in note for note in notes))
            self.assertIn("no directed relationships", (plots / "notes.txt").read_text(encoding="utf-8"))

    def test_plots_skip_when_historical_and_influence_are_missing(self) -> None:
        result = _fixture(
            historical={1: None, 2: None, 3: None, 4: None},
            influence={1: None, 2: None, 3: None, 4: None},
        )
        with tempfile.TemporaryDirectory() as temporary:
            notes = save_plots(result, Path(temporary))
        joined = "\n".join(notes)
        self.assertIn("actual_vs_predicted.png was not created", joined)
        self.assertIn("junction_traffic_comparison.png was not created", joined)
        self.assertIn("incoming_influence.png was not created", joined)

    def test_partial_missing_influence_is_noted(self) -> None:
        result = _fixture(influence={4: None})
        with tempfile.TemporaryDirectory() as temporary:
            plots = Path(temporary)
            notes = save_plots(result, plots)
            self.assertTrue((plots / "incoming_influence.png").is_file())
        self.assertTrue(any("omits junctions with no finite influence index: 4" in note for note in notes))


if __name__ == "__main__":
    unittest.main()
