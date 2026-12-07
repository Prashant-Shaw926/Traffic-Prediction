# Historical simulation workflow

This document describes the existing historical traffic-network simulation and the command-line export added around it. Training is unchanged. The CLI calls `run_simulation()` in `ml/simulation/simulation_engine.py`. It does not fit a new model and it does not edit saved weights or scalers.

## Predicted traffic, historical traffic, relationship strength, and influence

These four quantities stay separate.

- **Predicted traffic** is the Spatial GRU vehicle-count forecast for one junction at the requested hour. It is `JunctionSimulationState.predicted_traffic`.
- **Historical traffic** is the vehicle count copied from `data/raw/traffic.csv` at that same hour. It is `historical_traffic`. A missing hour stays missing. It is not filled with zero and it is not replaced by the prediction.
- **Relationship strength** is the absolute Pearson correlation of one selected lagged pair, `JunctionRelationship.absolute_correlation`. The signed correlation is stored separately in `correlation`. Strength is not a vehicle count. A larger absolute value means a stronger linear association inside the 168-hour window. It does not mean a physical road and it does not mean a cause.
- **Incoming influence index** is `incoming_influence`. For junction j at time T it is the sum of `absolute_correlation * V_source(T - lag)` over selected source junctions whose lagged hour is present. The formula is an index. It is not a predicted vehicle count and it is not evidence of physical causation. When no source term is included, the index is null.

`prediction_error` in the exports is `predicted_traffic - historical_traffic` for that hour when both values are finite. It is a reporting difference. It is not RMSE, MAE, MAPE, or R². Those metrics stay in the existing evaluation reports.

## 1. Project architecture

```text
ml/simulation/
├── config.py                  window length, junctions, lags, dataset end
├── data_provider.py           hourly window from data/raw/traffic.csv
├── network_relationship.py    lagged Pearson selection
├── traffic_influence.py       influence index
├── simulation_engine.py       run_simulation()
├── models.py                  result dataclasses
├── cli.py                     terminal entry
├── export.py                  JSON and CSV for one timestamp
├── visualization.py           PNG figures for one timestamp
├── batch.py                   several timestamps, one run_simulation call each
├── experiment_export.py       consolidated tables and report.md
├── experiment_statistics.py   descriptive MAE, RMSE, and relationship summaries
├── experiment_plots.py        figures across timestamps
└── tests/
```

`run_simulation(timestamp)` builds the historical window, discovers relationships, calculates influence, then asks the existing Spatial GRU service for one prediction per supported junction. The Flask route `POST /api/simulation` calls the same function through `backend/services/simulation_api.py`. The React simulation view draws that JSON. The CLI uses the same function and, when asked, writes a separate run folder under `results/simulation_runs/`.

Saved artifacts used for inference, and left unchanged by this workflow:

```text
models/trained/gru/spatial/model.keras
models/artifacts/spatial/feature_scaler.joblib
models/artifacts/spatial/target_scaler.joblib
models/artifacts/spatial/feature_config.json
```

## 2. Simulation workflow

For one hour-aligned timestamp T:

1. Reject a blank, unparseable, or non-hourly timestamp.
2. Reject T after the configured dataset end, `2017-06-30 23:00:00`, or after the latest raw timestamp.
3. Reject T when any supported junction lacks the endpoint hour or has fewer than 24 observations inside the window.
4. Load raw rows for junctions 1–4 with `DateTime <= T`, then keep the 168 hours ending at T. Hours after T are excluded. Missing hours are not interpolated.
5. For every ordered pair of distinct junctions, select one lag.
6. Calculate the influence index from exact lagged source counts.
7. Run Spatial GRU inference once per junction. `Vehicles(T)` is not a model input. The observed count at T is returned beside the prediction.

The three products of steps 5–7 are not substituted for one another.

## 3. CLI usage

From the repository root:

```powershell
$env:KERAS_BACKEND="torch"
.\.venv\Scripts\python.exe -m ml.simulation.cli simulate --datetime "2017-06-15T10:00"
```

That command prints the simulation and does not write files.

Write JSON, both CSV files, and the figures into a new run folder. The example path below is the folder already stored for 15 June 2017. Running the command again replaces the files in that folder. For a new export, choose a directory that does not exist yet.

```powershell
$env:KERAS_BACKEND="torch"
.\.venv\Scripts\python.exe -m ml.simulation.cli simulate --datetime "2017-06-15T10:00" --output-dir "results/simulation_runs/2017-06-15_10-00"
```

Flags:

- `--output-dir DIR` is the run folder. Used alone, it writes `simulation.json`, `junction_summary.csv`, `relationships.csv`, and `plots/`.
- `--no-plots` keeps the JSON and CSV from that folder and skips figures.
- `--export-json` writes only `simulation.json`. Without `--output-dir`, the folder is `results/simulation_runs/YYYY-MM-DD_HH-MM/` under the repository root.
- `--export-csv` writes only the two CSV files, with the same default folder rule.
- Passing `--export-json` or `--export-csv` selects those files only. Figures are written when `--output-dir` is set and neither export flag is set, unless `--no-plots` is present.

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Simulation finished and the printed validation status is ok |
| 1 | Unexpected failure, export I/O failure, or validation failed |
| 2 | Invalid timestamp, non-hourly timestamp, insufficient history, or a time after the dataset end |
| 3 | A Spatial GRU model, scaler, or feature-config file was missing |
| 4 | Spatial GRU prediction failed |

The terminal report shows the requested timestamp, the observed minimum and maximum `DateTime` in the raw file, the 168-hour simulation window, the configured dataset end, the model name, the feature count, the lookback, the relationship method, and the supported lags. Junction and relationship tables follow. Validation checks that `historical_simulation` is true, that junctions are `(1, 2, 3, 4)` in that order, and that every prediction is finite.

## 4. Simulation input requirements

- The timestamp is hour-aligned. `2017-06-15T10:30` is rejected.
- The configured end is `2017-06-30 23:00:00` in `SimulationConfig.dataset_end`. A later timestamp is rejected because the file has no history for the lookback or the simulation window.
- The window length is 168 hours, including T. Each supported junction must contain T and at least 24 observations in that window.
- Supported junctions are 1, 2, 3, and 4. Supported candidate lags are 1, 2, 3, 24, and 168 hours.
- A relationship needs at least 24 timestamp-aligned pairs.
- The raw file is `data/raw/traffic.csv` with columns `DateTime`, `Junction`, and `Vehicles`. Rows are not imputed.

Junction 4 begins later than junctions 1–3. Early timestamps can fail with "Insufficient historical data for the requested simulation timestamp." even when they are before the dataset end.

## 5. Spatial GRU inference integration

Runtime inference loads the saved Spatial GRU and the spatial scalers. It does not refit them. The live model name is `Spatial_GRU`, with 53 features and lookback 168. `historical_simulation` is true for a timestamp inside the processed history.

`Vehicles(T)` is excluded from the feature tensor. The service returns the forecast as `predicted_vehicles`. The simulation engine stores that value as predicted traffic and reads the raw count at T separately as historical traffic.

If `model.keras`, either scaler, or `feature_config.json` is missing, loading raises `FileNotFoundError` and the CLI exits with code 3. This workflow does not create or replace those files.

## 6. Dynamic relationship discovery

Relationships are recalculated for the requested window. There is no stored road list and no minimum-strength cutoff.

For each ordered pair of distinct junctions, the lag with the largest absolute Pearson correlation is kept. If two lags tie, the earlier lag in `(1, 2, 3, 24, 168)` is kept. The signed correlation is stored. A constant series, a non-finite correlation, or fewer than 24 pairs makes that lag invalid. An invalid lag is skipped. It is not stored as zero.

The selected record is a `JunctionRelationship`: source, target, `lag_hours`, `correlation`, `absolute_correlation`, `paired_observations`, and the window bounds.

## 7. Lagged Pearson correlation methodology

For lag k, each pair is `V_source(t - k)` with `V_target(t)`, matched on the actual timestamp inside the window ending at T. Adjacent CSV rows are not assumed to be adjacent hours. A missing hour is skipped, not filled.

Pearson correlation measures linear association in that window. It is not a causal effect. A negative correlation is a valid result when its absolute value is the largest among the candidate lags. The sign is kept. The influence weight uses the absolute value, so a positive source count still adds a non-negative term.

## 8. Traffic influence calculation

```text
I_j(T) = sum(absolute_correlation(i -> j) * V_i(T - k_ij))
```

Each selected relationship contributes one term when the source observation at `T - lag` exists in the window. The contribution record stores the signed correlation, the absolute weight, the source timestamp, the source vehicle count, and the product.

If that exact source hour is missing, the term is excluded with reason `missing exact source observation`. It is not replaced by zero. Other exclusion reasons are a source that equals the target, a relationship window that does not end at T, and a source timestamp after T. Excluded terms are listed on the influence result and in `simulation.json`. They are not drawn as edges.

`valid_source_count` is the number of included terms. If that count is zero, `incoming_influence` is null.

## 9. JSON and CSV export formats

Files are written only inside the chosen run directory. Existing files under `results/` outside that directory are not replaced.

`simulation.json` is the API document from `serialize_simulation()`, plus `prediction_error` on each junction. It includes metadata, relationships, influence contributions, excluded contributions, and the influence formula text. Junctions are ordered by id. Relationships are ordered by source, target, then lag. Non-finite floats are JSON `null`. The writer uses `allow_nan=False`, so `NaN` and `Infinity` are not emitted.

`junction_summary.csv` columns:

`timestamp`, `junction_id`, `predicted_traffic`, `historical_traffic`, `prediction_error`, `incoming_influence`, `valid_source_count`

`relationships.csv` columns:

`source_junction`, `target_junction`, `correlation`, `selected_lag`, `relationship_strength`, `paired_observations`, `window_start`, `window_end`

`selected_lag` is `lag_hours`. `relationship_strength` is `absolute_correlation`. Empty cells are missing or non-finite values. Row order follows junction id, then source and target. The same inputs produce the same files.

## 10. Visualization descriptions

Figures are PNG files at 200 dpi under `plots/`. Matplotlib draws them. No extra graph library is required.

Each figure includes the simulation timestamp, model name, feature count, and lookback.

- `actual_vs_predicted.png` — one panel per junction. Historical and predicted bars use vehicle counts. Each panel states the prediction error, predicted minus historical. The file is omitted when every junction lacks historical traffic.
- `relationship_network.png` — junctions are nodes and selected relationships are directed edges. Line width is absolute correlation. A solid arc runs from the lower junction id to the higher id, and a dashed arc runs the other way, on the opposite side of the chord. Signed r and the selected lag are listed under the figure. Positive and negative associations use different colors. The title states that the edges are lagged statistical associations, not physical roads and not causal effects. The file is omitted when no relationship was discovered.
- `relationship_strength.png` — one bar per directed pair. The axis is fixed to the valid absolute-correlation range, 0 to 1. Each bar is labeled with the absolute correlation to four decimal places. The pair label includes the selected lag. The file is omitted when no relationship was discovered.
- `incoming_influence.png` — influence index by junction, annotated with the valid source count. A junction with a null index is omitted from the bars and named in the notes. The file is omitted when every index is missing. The axis is not labeled as vehicles.
- `junction_traffic_comparison.png` — signed prediction error by junction, predicted minus historical. It does not repeat the historical and predicted levels from `actual_vs_predicted.png`. The file is omitted when no junction has both values.

When a figure is omitted, or a bar is dropped because a value is missing, the reason is written to `plots/notes.txt` and printed by the CLI under `Plot notes`. A missing value is not drawn as zero.

## 11. Testing procedure

New CLI, export, and plot tests live in `ml/simulation/tests/test_cli_export.py`. They build an in-memory `TrafficNetworkSimulation` and patch `run_simulation` or `load_spatial_artifacts`. They do not execute the neural network. Invalid timestamps, non-hourly timestamps, and timestamps after the dataset end go through the real input checks, which fail before model load. Missing-artifact coverage patches `load_spatial_artifacts` to raise `FileNotFoundError` and checks that the saved artifact bytes are unchanged.

From the repository root, the simulation regression is:

```powershell
$env:KERAS_BACKEND="torch"
.\.venv\Scripts\python.exe -m unittest ml.simulation.tests.test_stage1 ml.simulation.tests.test_stage2 ml.simulation.tests.test_stage3 ml.simulation.tests.test_stage4 ml.simulation.tests.test_stage7 ml.simulation.tests.test_stage8 ml.simulation.tests.test_cli_export ml.simulation.tests.test_batch ml.simulation.tests.test_experiment_statistics
```

Stage 4 and stage 7 call the saved Spatial GRU. The other modules do not. Do not delete or edit the stage 1–8 tests to make this command pass.

Batch behavior is covered by `ml/simulation/tests/test_batch.py`. Descriptive MAE, RMSE, lag frequency, and lag-change calculations are covered by `ml/simulation/tests/test_experiment_statistics.py`. Those tests patch `run_simulation` except for invalid and post-dataset timestamps, which fail in the existing input checks. Add those modules to the command above when checking the batch runner.

## 11a. Regression metrics

Held-out model comparison uses `ml/evaluation/metrics.py`. For predictions `y_pred` and observations `y_true`:

- RMSE is the square root of the mean of `(y_pred - y_true)^2`.
- MAE is the mean of `|y_pred - y_true|`.
- MAPE, in percent, is the mean of `|y_pred - y_true| / max(|y_true|, 1e-6)`, multiplied by 100.
- R² is `1 - SS_res / SS_tot`. It is not finite when `SS_tot` is 0.

The simulation export's `prediction_error` is the single-hour difference `predicted_traffic - historical_traffic`. It is not RMSE, MAE, MAPE, or R². Those remain in the existing comparison, ablation, and metrics files.

## 11b. Multi-timestamp batch

```powershell
$env:KERAS_BACKEND="torch"
.\.venv\Scripts\python.exe -m ml.simulation.cli batch --datetimes "2017-06-15T10:00" "2017-06-20T10:00" "2017-06-25T10:00"
```

Each timestamp calls `run_simulation()` once. A failure is recorded and does not delete earlier successes. The default folder is `results/simulation_experiments/batch_YYYYMMDD_HHMMSS/`. If that folder, or `--output-dir`, already exists, the command exits without writing.

Inside a new batch folder:

- `runs/<YYYY-MM-DD_HH-MM>/` — the same single-timestamp JSON, CSV, and plots.
- `experiment_summary.json` — requested timestamps, success and failure counts, model, features, lookback, supported lags, observed dataset range, relationship method, and status `completed`, `partial`, or `failed`. Model fields are null when every timestamp fails.
- `junction_results.csv` — timestamp, junction, predicted traffic, historical traffic, prediction error, absolute prediction error, influence index, valid source count.
- `relationship_results.csv` — timestamp, source, target, signed correlation, absolute correlation, selected lag, and relationship strength. Relationship strength is `absolute_correlation`.
- `influence_results.csv` — timestamp, junction, influence index, valid source count.
- `run_status.csv` — one row per requested timestamp.
- `experiment_statistics.json` — descriptive overall MAE and RMSE, per-junction MAE, RMSE, and mean signed error, the maximum absolute error, relationship counts, mean and population standard deviation of relationship strength, selected-lag frequency, and the lag-change count. These numbers summarize the exported rows. They are not the held-out test-set metrics.
- `plots/` — historical versus predicted over time, prediction-error trend, influence over time, outgoing relationship strength in one panel per source junction with the y-axis fixed at 0 to 1, a relationship-strength heatmap, selected-lag counts, a stability grid, and one network figure per successful timestamp. A gray cell means the pair was absent. It is not a correlation of zero. Lines are not interpolated across a missing hour. Stability row labels say `Lag unchanged` or `Lag changed` from the observed selected lags.
- `report.md` — configuration, run status, the descriptive summaries above, per-junction rows, relationship and influence findings, and limitations. It quotes the tables in that folder.

The batch command exits 0 only when every timestamp succeeds.

Earlier folders, including `results/simulation_experiments/batch_20261207_114103/` and `results/simulation_experiments/batch_20261207_115552/`, are left unchanged. `results/simulation_experiments/batch_20261207_211941/` is a later run whose `report.md` includes the descriptive summaries. Running the command again creates another folder and does not replace any of these.

## 12. Limitations and assumptions

- The application replays historical hours. It is not a live forecast service. A timestamp after 2017-06-30 23:00 has no supporting history.
- Pearson correlation is not causation. Discovered edges are not verified physical road connections.
- There is no strength threshold. A weak correlation can still be the selected lag for a pair.
- The influence index uses absolute correlation, so the sign of the association is not the sign of the contribution when the source count is positive.
- A missing source hour removes that term. It does not impute traffic.
- Spatial GRU is an hourly vehicle-count model with a fixed 168-hour lookback and the saved 53-feature configuration. This workflow does not retrain it and does not change the comparison, ablation, or preprocessing results.
- Per-hour `prediction_error` is not a test-set metric. Model comparison remains in the existing evaluation scripts.
- Descriptive MAE and RMSE in a batch report summarize only that experiment's exported hours. They do not establish model generalization, and a few timestamps do not establish long-term relationship stability.
- June demonstration hours are not proof of a negative correlation or of an excluded source. Those cases are covered by in-memory tests.

## 13. Reproducibility instructions

1. Use the repository virtual environment `.venv` and Python from that environment.
2. Set `$env:KERAS_BACKEND="torch"` before any command that loads Keras.
3. Leave `models/trained/gru/spatial/`, `models/artifacts/spatial/`, and the existing `results/` reports in place. A single timestamp can use a new folder under `results/simulation_runs/`. A batch uses a new folder under `results/simulation_experiments/`. Do not point either command at an existing folder.
4. Run the print-only command in section 3 for `2017-06-15T10:00`. Do not pass `--output-dir results/simulation_runs/2017-06-15_10-00` again. That folder is already stored, and the single-run writer replaces files inside an existing directory.
5. Confirm that stored run folder contains `simulation.json`, `junction_summary.csv`, `relationships.csv`, and `plots/`.
6. Run the unittest command in section 11.
7. Confirm the four spatial artifact files have the same bytes after the run as before it. A simulation reads them. It does not rewrite them.
